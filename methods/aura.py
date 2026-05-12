"""
AURA — Adaptive Update through Representation Adaptation (FC + BatchNorm variant).
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from dataclasses import dataclass
from copy import deepcopy

from methods.base import TTAMethod
from utils.registry import ADAPTATION_REGISTRY

logger = logging.getLogger(__name__)


@ADAPTATION_REGISTRY.register()
class AURA(TTAMethod):
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)

        # Hyperparameters specific to AURA
        self.default_latent_dim = cfg.AURA.LATENT_DIM
        self.obs_cov_scale = cfg.AURA.OBS_COV_SCALE
        self.gamma = cfg.AURA.GAMMA
        self.init_cov_scale = cfg.AURA.INIT_COV_SCALE
        
        self.bn_grouping_mode = getattr(cfg.AURA, "BN_GROUPING_MODE", "shared_all_bn")
        self.stage_selection = getattr(cfg.AURA, "STAGE_SELECTION", [])
        
        self.model.eval()
        self.model.requires_grad_(False)

        # Discover blocks
        # We store everything fundamentally needed sequentially inside lists.
        self.block_names = []
        self.A_list = nn.ParameterList()
        self.phi_list = nn.ParameterList()
        
        self._meta_param_names_tuple = ()
        self._meta_shapes_tuple = ()
        self._meta_latent_dims_tuple = ()
        self._meta_numels_tuple = ()
        
        # Initial stats
        self.z_list = []
        self.cov_list = []
        self.z_init_list = []
        self.cov_init_list = []
        
        self._setup_blocks(cfg)
        self._A_tuple = tuple(self.A_list)
        self._phi_tuple = tuple(self.phi_list)
        self._cache_init_state()
        self._setup_slicing()
        
        self.R = torch.eye(num_classes, device=self.device) * self.obs_cov_scale

        # ------------------------------------------------------------------
        # Jacobian computation mode.
        # jacrev scales with num_classes (output dim): OOM risk at 1000 classes.
        # jacfwd scales with the sum of latent_dims (input dim): cheaper when
        # num_classes >= latent_dim. Chosen once at init and held for the run.
        # ------------------------------------------------------------------
        _mode_cfg = getattr(cfg.AURA, "JACOBIAN_MODE", "auto").lower()
        _total_latent_dim = sum(self._meta_latent_dims_tuple)
        # Optional chunking for jacrev: bounds peak memory when vmapping
        # over num_classes (1000 on ImageNet). 0 = unchunked.
        _chunk = int(getattr(cfg.AURA, "JAC_CHUNK_SIZE", 0)) or None
        def _mk_rev():
            return (lambda f, argnums=0: torch.func.jacrev(f, argnums=argnums, chunk_size=_chunk)) if _chunk else torch.func.jacrev
        if _mode_cfg == "rev":
            self._jac_fn = _mk_rev()
            _chosen = f"rev (forced, chunk={_chunk})"
        elif _mode_cfg == "fwd":
            self._jac_fn = torch.func.jacfwd
            _chosen = "fwd (forced)"
        elif _mode_cfg == "auto":
            # When any non-fc block is selected, jacfwd vmaps full-network
            # forwards over `total_latent_dim` tangent vectors, blowing peak
            # activation memory through the backbone. Force jacrev (with
            # chunking over num_classes) for any backbone-touching config.
            _has_backbone_block = any(b != "fc" for b in self.block_names)
            if _has_backbone_block:
                # Default chunk_size=1 if user didn't set one — strictly bounds peak.
                if _chunk is None:
                    _chunk = 1
                    _mk_rev_local = lambda: (lambda f, argnums=0: torch.func.jacrev(f, argnums=argnums, chunk_size=1))
                else:
                    _mk_rev_local = _mk_rev
                self._jac_fn = _mk_rev_local()
                _chosen = f"rev (auto; backbone block present, chunk={_chunk})"
            elif num_classes >= max(_total_latent_dim, 100):
                self._jac_fn = torch.func.jacfwd
                _chosen = f"fwd (auto; fc-only, num_classes={num_classes} >= latent_dim={_total_latent_dim})"
            else:
                self._jac_fn = _mk_rev()
                _chosen = f"rev (auto; num_classes={num_classes} < latent_dim={_total_latent_dim}, chunk={_chunk})"
        else:
            raise ValueError(
                f"AURA: unknown JACOBIAN_MODE '{_mode_cfg}'. "
                "Expected one of: 'auto', 'rev', 'fwd'."
            )
        logger.info(
            f"AURA: Jacobian mode = {_chosen} "
            f"(num_classes={num_classes}, total_latent_dim={_total_latent_dim})"
        )

        # Timing state
        self._timing_enabled = cfg.TIMING.ENABLED
        self._timing_warmup = cfg.TIMING.WARMUP_SAMPLES
        self._timing_target = cfg.TIMING.NUM_MEASUREMENTS
        self._timing_results = []
        self._timing_sample_counter = 0

        if hasattr(cfg.AURA, "OFFLINE_CKPT") and cfg.AURA.OFFLINE_CKPT != "":
            self._load_and_validate_checkpoint(cfg.AURA.OFFLINE_CKPT)

    def _setup_blocks(self, cfg):
        # 1. Setup FC block (Only if requested)
        if "fc" in self.stage_selection:
            fc_names = []
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Linear):
                    if module.out_features == self.num_classes:
                        last_fc_name = name

            logger.info(f"AURA: Identified classifier FC layer as '{last_fc_name}'")
            self._register_block("fc", [f"{last_fc_name}.weight", f"{last_fc_name}.bias"])
        
        # 2. Setup BN blocks.
        # "stage_N" maps to a tuple of possible prefixes covering torchvision
        # ResNets (layerN.), RobustBench WRN variants (blockN.), and
        # Hendrycks2020AugMix_ResNeXt (stage_N.).
        # WRN-28-10 only has stage_1..stage_3 (no layer4/block4); ResNet-50 adds stage_4.
        # ResNeXt (Hendrycks CIFAR-100) has stage_1..stage_3 only (no stage_4).
        stage_mappings = {
            "stage_1": ("layer1.", "block1.", "stage_1."),
            "stage_2": ("layer2.", "block2.", "stage_2."),
            "stage_3": ("layer3.", "block3.", "stage_3."),
            "stage_4": ("layer4.", "block4."),
            "fc": None, # Handled above, added here to avoid ValueError
        }

        # Detect backbone family for stage_4 validity check.
        # Unwrap a possible Sequential(normalize, core) wrapper used by RobustBench.
        _probe = self.model
        if isinstance(_probe, nn.Sequential) and len(_probe) >= 2:
            _probe = _probe[1]
        _has_layer4 = hasattr(_probe, "layer4")
        _has_block4 = hasattr(_probe, "block4")

        if "stage_4" in self.stage_selection and not (_has_layer4 or _has_block4):
            raise ValueError(
                "AURA: STAGE_SELECTION contains 'stage_4' but the backbone has no "
                "layer4/block4 module. stage_4 is only valid for ResNet-50-style "
                "backbones — WRN-28-10 has only stage_1..stage_3."
            )

        if self.bn_grouping_mode == "shared_all_bn":
            # Collect all BNs
            shared_bn_names = []
            for name, module in self.model.named_modules():
                if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    # WRN typically only contains BNs inside layer1, layer2, layer3 and the final bn.
                    shared_bn_names.extend([f"{name}.weight", f"{name}.bias"])
            if len(shared_bn_names) > 0:
                self._register_block("shared_all_bn", shared_bn_names)

        elif self.bn_grouping_mode == "per_stage_bn":
            for stage_target in self.stage_selection:
                if stage_target == "fc":
                    continue
                if stage_target not in stage_mappings:
                    # Fallback: treat as a literal BN leaf name (e.g., "bn1") or
                    # module-name suffix (e.g., "layer4.2.bn3"). Register every
                    # BN whose name == stage_target or ends with ".<stage_target>".
                    bn_names = []
                    for name, module in self.model.named_modules():
                        if not isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                            continue
                        if name == stage_target or name.endswith("." + stage_target):
                            bn_names.extend([f"{name}.weight", f"{name}.bias"])
                    if len(bn_names) > 0:
                        logger.info(f"AURA: name-filter '{stage_target}' matched {len(bn_names)//2} BN modules")
                        self._register_block(stage_target.replace(".", "_"), bn_names)
                    else:
                        logger.warning(f"AURA: name-filter '{stage_target}' yielded no BN parameters")
                    continue

                prefix = stage_mappings[stage_target]
                # Match on a path segment, not just startswith, so wrappers like
                # Sequential(normalize, core) (names like "1.layer1.0.bn1") still hit.
                if isinstance(prefix, tuple):
                    prefix_tokens = tuple(p.rstrip(".") for p in prefix)
                else:
                    prefix_tokens = (prefix.rstrip("."),)
                stage_bn_names = []
                for name, module in self.model.named_modules():
                    if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                        segments = name.split(".")
                        if any(tok in segments for tok in prefix_tokens):
                            stage_bn_names.extend([f"{name}.weight", f"{name}.bias"])
                
                if len(stage_bn_names) > 0:
                    self._register_block(stage_target, stage_bn_names)
                else:
                    logger.warning(f"AURA: Stage selection '{stage_target}' yielded no BN parameters!")
        else:
            raise ValueError(f"Unknown BN_GROUPING_MODE: {self.bn_grouping_mode}")

    def _register_block(self, block_name, param_names):
        state_dict = dict(self.model.named_parameters())
        
        shapes = []
        tensors = []
        for p_name in param_names:
            if p_name not in state_dict:
                raise ValueError(f"Parameter {p_name} not found in model.")
            p_tensor = state_dict[p_name]
            shapes.append(p_tensor.shape)
            tensors.append(p_tensor.detach().clone().flatten())
            
        phi_vector = torch.cat(tensors).to(self.device).unsqueeze(0)
        num_params = phi_vector.shape[1]
        
        # Use a properly scaled random normal bounding to uniformly wake up all parameter streams across depth bounds natively!
        A_init = torch.randn(self.default_latent_dim, num_params, device=self.device) / (num_params ** 0.5)
        A = nn.Parameter(A_init)
        phi = nn.Parameter(phi_vector, requires_grad=False)
        
        self.block_names.append(block_name)
        self.A_list.append(A)
        self.phi_list.append(phi)
        
        # Append metadata functionally
        self._meta_param_names_tuple += (tuple(param_names),)
        self._meta_shapes_tuple += (tuple(shapes),)
        self._meta_latent_dims_tuple += (self.default_latent_dim,)
        import math
        self._meta_numels_tuple += (tuple(math.prod(s) for s in shapes),)
        
        # Init Kalman state for this block
        z = torch.zeros(self.default_latent_dim, device=self.device)
        cov = torch.eye(self.default_latent_dim, device=self.device) * self.init_cov_scale
        
        self.z_list.append(z)
        self.cov_list.append(cov)
        self.z_init_list.append(z.clone())
        self.cov_init_list.append(cov.clone())
        
        logger.info(f"AURA: Registered block '{block_name}' with {num_params} params, latent_dim={self.default_latent_dim}")

    def _setup_slicing(self):
        self.can_slice = False
        # stage_order gives the depth index used by the head/tail builders below.
        # fc is the final "stage" (deepest), so the earliest adapted stage determines
        # how much of the backbone can be cached as a frozen head.
        # Indices: stage_1=0, stage_2=1, stage_3=2, stage_4=3, fc=4.
        earliest_stage_idx = 999
        stage_order = ["stage_1", "stage_2", "stage_3", "stage_4", "fc"]
        for b in self.block_names:
            if b in stage_order:
                earliest_stage_idx = min(earliest_stage_idx, stage_order.index(b))
            elif b == "shared_all_bn":
                earliest_stage_idx = 0

        if earliest_stage_idx == 0 or earliest_stage_idx == 999:
            return

        inner = self.model
        has_norm_wrapper = False
        if isinstance(inner, nn.Sequential) and len(inner) >= 2:
            has_norm_wrapper = True
            norm_layer = inner[0]
            inner = inner[1]

        is_tv = hasattr(inner, 'layer2') and hasattr(inner, 'layer3')
        is_rb = hasattr(inner, 'block2') and hasattr(inner, 'block3')

        if not (is_tv or is_rb): return

        # Does this TV backbone have a layer4 (ResNet-50) or not (WRN-28-10)?
        tv_has_layer4 = is_tv and hasattr(inner, 'layer4')
        # Analogous RB check (none of the current backbones have block4, but keep symmetric).
        rb_has_block4 = is_rb and hasattr(inner, 'block4')

        self.can_slice = True
        self.inner_model = inner

        if is_tv:
            # Torchvision ResNet-style head/tail.
            # Head runs all stages strictly BEFORE the earliest adapted stage.
            # Tail replays from the earliest adapted stage through fc.
            # idx 0 -> stage_1, 1 -> stage_2, 2 -> stage_3, 3 -> stage_4, 4 -> fc.
            def head_impl(self_outer, x):
                if has_norm_wrapper: x = norm_layer(x)
                # Typical torchvision ResNet stem: conv1 -> bn1 -> relu -> maxpool.
                x = inner.conv1(x)
                if hasattr(inner, 'bn1'): x = inner.bn1(x)
                if hasattr(inner, 'relu'): x = inner.relu(x)
                if hasattr(inner, 'maxpool'): x = inner.maxpool(x)
                if earliest_stage_idx > 0: x = inner.layer1(x)
                if earliest_stage_idx > 1: x = inner.layer2(x)
                if earliest_stage_idx > 2: x = inner.layer3(x)
                if earliest_stage_idx > 3 and tv_has_layer4: x = inner.layer4(x)
                return x

            def tail_impl(self_outer, z_frozen):
                x = z_frozen
                if earliest_stage_idx <= 1: x = inner.layer2(x)
                if earliest_stage_idx <= 2: x = inner.layer3(x)
                if earliest_stage_idx <= 3 and tv_has_layer4: x = inner.layer4(x)
                if earliest_stage_idx <= 4:
                    # Final pooling + classifier. WRN uses bn+relu+avgpool+view; TV ResNet uses avgpool+flatten.
                    if tv_has_layer4:
                        # Torchvision ResNet-50 path: avgpool is AdaptiveAvgPool2d, then flatten, then fc.
                        x = inner.avgpool(x)
                        x = torch.flatten(x, 1)
                    else:
                        # RobustBench WRN-28-10 TV-style path (no layer4): final bn + relu before avgpool.
                        if hasattr(inner, 'bn'): x = inner.bn(x)
                        if hasattr(inner, 'relu'): x = inner.relu(x)
                        x = inner.avgpool(x)
                        x = x.view(x.size(0), -1)
                return inner.fc(x)
        else:
            def head_impl(self_outer, x):
                if has_norm_wrapper: x = norm_layer(x)
                out = inner.conv1(x)
                if earliest_stage_idx > 0: out = inner.block1(out)
                if earliest_stage_idx > 1: out = inner.block2(out)
                if earliest_stage_idx > 2: out = inner.block3(out)
                if earliest_stage_idx > 3 and rb_has_block4: out = inner.block4(out)
                return out

            def tail_impl(self_outer, z_frozen):
                out = z_frozen
                if earliest_stage_idx <= 1: out = inner.block2(out)
                if earliest_stage_idx <= 2: out = inner.block3(out)
                if earliest_stage_idx <= 3 and rb_has_block4: out = inner.block4(out)
                if earliest_stage_idx <= 4:
                    out = inner.relu(inner.bn1(out))
                    out = F.adaptive_avg_pool2d(out, (1, 1))
                    out = torch.flatten(out, 1)
                return inner.fc(out)

        self.head_fn = head_impl
        self.tail_fn = tail_impl
        self.original_forward = self.model.forward
        logger.info(f"AURA: Graph splicing initialized successfully. Truncating up to stage block {earliest_stage_idx}.")

    def _cache_init_state(self):
        self._aura_fc_z_init_list = [z.detach().clone() for z in self.z_list]
        self._aura_fc_cov_init_list = [c.detach().clone() for c in self.cov_list]

    def reset(self):
        for model, model_state in zip(self.models, self.model_states):
            model.load_state_dict(model_state, strict=True)
        self.z_list = [z.detach().clone() for z in self._aura_fc_z_init_list]
        self.cov_list = [c.detach().clone() for c in self._aura_fc_cov_init_list]

    def _load_and_validate_checkpoint(self, ckpt_path):
        ckpt_file = ckpt_path + "/last_params.pth" if not ckpt_path.endswith(".pth") else ckpt_path
        state = torch.load(ckpt_file, map_location=self.device)
        
        # --- Topological validation ---
        ckpt_blocks = state.get("blocks", {})
        if set(ckpt_blocks.keys()) != set(self.block_names):
            raise ValueError(
                f"AURA: Checkpoint blocks {sorted(ckpt_blocks.keys())} "
                f"do not match configured blocks {sorted(self.block_names)}!"
            )

        for i, b_name in enumerate(self.block_names):
            b_state = ckpt_blocks[b_name]
            if b_state["A"].shape != self.A_list[i].shape:
                raise ValueError(
                    f"AURA: Checkpoint A shape {b_state['A'].shape} "
                    f"mismatches configured {self.A_list[i].shape} for block '{b_name}'!"
                )
            self.A_list[i].data = b_state["A"].to(self.device)
            self.phi_list[i].data = b_state["phi"].to(self.device)

        # --- Re-cache tuples so all downstream code uses the loaded values ---
        self._A_tuple = tuple(self.A_list)
        self._phi_tuple = tuple(self.phi_list)

        # --- Verification: confirm the loaded values are actually used ---
        for i, b_name in enumerate(self.block_names):
            a_match = torch.equal(self._A_tuple[i].data, self.A_list[i].data)
            phi_match = torch.equal(self._phi_tuple[i].data, self.phi_list[i].data)
            logger.info(
                f"  [{b_name}] A shape={tuple(self.A_list[i].shape)}, "
                f"A_norm={self.A_list[i].data.norm():.4f}, "
                f"phi_norm={self.phi_list[i].data.norm():.4f}, "
                f"tuple_synced={a_match and phi_match}"
            )
            if not (a_match and phi_match):
                raise RuntimeError(
                    f"AURA: CRITICAL — cached tuple for block '{b_name}' "
                    f"does not match loaded A_list/phi_list after checkpoint load!"
                )

        # --- Metadata consistency checks (warn, don't crash) ---
        ckpt_latent = state.get("latent_dim")
        if ckpt_latent is not None and ckpt_latent != self.default_latent_dim:
            logger.warning(
                f"AURA: Checkpoint latent_dim={ckpt_latent} differs from "
                f"config latent_dim={self.default_latent_dim}"
            )
        ckpt_nc = state.get("num_classes")
        if ckpt_nc is not None and ckpt_nc != self.num_classes:
            logger.warning(
                f"AURA: Checkpoint num_classes={ckpt_nc} differs from "
                f"current num_classes={self.num_classes}"
            )
        ckpt_gamma = state.get("gamma")
        if ckpt_gamma is not None and ckpt_gamma != self.gamma:
            logger.warning(
                f"AURA: Checkpoint gamma={ckpt_gamma} differs from "
                f"config gamma={self.gamma}"
            )

        logger.info(f"AURA: Successfully loaded and verified offline checkpoint from {ckpt_file}")

    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if hasattr(m, 'inplace'):
                m.inplace = False

    def train(self, mode=True):
        super().train(mode)
        # Protect base model from jacrev inplace training traces recursively applying state buffers
        if hasattr(self, 'model'):
            self.model.eval()
        return self

    def collect_params(self):
        return [], []

    def setup_optimizer(self):
        return None

    def copy_model_and_optimizer(self):
        model_states = [deepcopy(model.state_dict()) for model in self.models]
        return model_states, None

    @staticmethod
    def _reconstruct_params(z_global, A_tuple, phi_tuple, param_names_tuple, shapes_tuple, latent_dims_tuple, numels_tuple):
        zs = torch.split(z_global, latent_dims_tuple, dim=-1)
        overrides = {}
        for z, A, phi, pnames, shapes, numels in zip(zs, A_tuple, phi_tuple, param_names_tuple, shapes_tuple, numels_tuple):
            theta = z @ A + phi.squeeze(0)
            theta_split = torch.split(theta, numels, dim=-1)
            for name, shape, t in zip(pnames, shapes, theta_split):
                overrides[name] = t.view(t.shape[:-1] + shape)
        return overrides

    @staticmethod
    def _obs_fn(z_global, x, base_model, A_tuple, phi_tuple, param_names_tuple, shapes_tuple, latent_dims_tuple, numels_tuple):
        overrides_dict = AURA._reconstruct_params(
            z_global, A_tuple, phi_tuple, param_names_tuple, shapes_tuple, latent_dims_tuple, numels_tuple
        )
        y_pred = torch.func.functional_call(base_model, overrides_dict, (x,), strict=False)
        return y_pred

    def _aura_fc_update_step(self, x, y, z_list, cov_list, y_pred_probs=None):
        z_global = torch.cat(z_list)
        
        # We fetch the exact static A/phi state from mathematically cached tuples
        A_tuple = self._A_tuple
        phi_tuple = self._phi_tuple
        
        if y_pred_probs is None:
            y_pred_batch = self._obs_fn(
                z_global, x, self.model, A_tuple, phi_tuple, self._meta_param_names_tuple, self._meta_shapes_tuple, self._meta_latent_dims_tuple, self._meta_numels_tuple
            )
            y_pred = F.softmax(y_pred_batch[0], dim=0)
        else:
            y_pred = y_pred_probs

        # Jacobian of obs fn w.r.t. the latent state (jacrev by default, jacfwd when
        # num_classes is large — chosen once in __init__; see self._jac_fn).
        H_global_batch = self._jac_fn(AURA._obs_fn, argnums=0)(
            z_global, x, self.model, A_tuple, phi_tuple, self._meta_param_names_tuple, self._meta_shapes_tuple, self._meta_latent_dims_tuple, self._meta_numels_tuple
        )
        H_global = H_global_batch[0]
        
        H_blocks = torch.split(H_global, self._meta_latent_dims_tuple, dim=1)
        
        z_new_list = []
        cov_new_list = []
        
        for i in range(len(self.block_names)):
            z_i, cov_i, H_i = z_list[i], cov_list[i], H_blocks[i]
            z_init, cov_init = self.z_init_list[i], self.cov_init_list[i]
            
            predict_mean = self.gamma * z_i + (1 - self.gamma) * z_init
            predict_cov = (self.gamma ** 2) * cov_i + (1 - self.gamma ** 2) * cov_init

            S = self.R + H_i @ predict_cov @ H_i.T
            C = predict_cov @ H_i.T
            K = torch.linalg.solve(S, C.T).T

            z_new = predict_mean + K @ (y - y_pred)
            cov_new = (torch.eye(self._meta_latent_dims_tuple[i], device=self.device) - K @ H_i) @ predict_cov
            
            z_new_list.append(z_new)
            cov_new_list.append(cov_new)

        return z_new_list, cov_new_list

    def forward_offline_step(self, ctx_imgs, ctx_labels, qry_imgs, qry_labels, z_list, cov_list):
        # Mirror the online forward_and_adapt slicing pattern: when can_slice
        # is set, precompute frozen-head features under no_grad and run jacrev
        # only over the tail. Eliminates per-class vmap activations through
        # the entire backbone.
        if getattr(self, "can_slice", False):
            import types
            with torch.no_grad():
                z_frozen_ctx = self.head_fn(self.model, ctx_imgs)
                z_frozen_qry = self.head_fn(self.model, qry_imgs)
            self.model.forward = types.MethodType(self.tail_fn, self.model)
            try:
                return self._forward_offline_step_inner(
                    z_frozen_ctx, ctx_labels, z_frozen_qry, qry_labels, z_list, cov_list
                )
            finally:
                self.model.forward = self.original_forward
        else:
            return self._forward_offline_step_inner(
                ctx_imgs, ctx_labels, qry_imgs, qry_labels, z_list, cov_list
            )

    def _forward_offline_step_inner(self, ctx_inp, ctx_labels, qry_inp, qry_labels, z_list, cov_list):
        x_c = ctx_inp[0:1]
        y_c = ctx_labels[0]

        y = torch.zeros(self.num_classes, device=self.device, dtype=x_c.dtype)
        y[y_c] = 1.0

        z_new_list, cov_new_list = self._aura_fc_update_step(x_c, y, z_list, cov_list)

        z_global_new = torch.cat(z_new_list)
        A_tuple = self._A_tuple
        phi_tuple = self._phi_tuple

        logits_q = self._obs_fn(
            z_global_new, qry_inp, self.model, A_tuple, phi_tuple, self._meta_param_names_tuple, self._meta_shapes_tuple, self._meta_latent_dims_tuple, self._meta_numels_tuple
        )
        loss_q = F.cross_entropy(logits_q, qry_labels)

        return logits_q, loss_q, z_new_list, cov_new_list

    @torch.no_grad()
    def forward_and_adapt(self, x, labels=None):
        """
        Two-phase online adaptation:
          Phase 1 (Adapt):  Perform NUM_ADAPT_SAMPLES supervised Kalman updates
                            using ground-truth labels on a subset of the batch.
          Phase 2 (Evaluate): Run a single batched forward pass on the FULL batch
                              using the updated latent state, and return those outputs.

        Args:
            x      : list with x[0] = imgs [B, C, H, W]
            labels : [B] integer ground-truth class labels (required)
        """
        imgs_test = x[0]
        batch_size = imgs_test.shape[0]

        if labels is None:
            logger.warning(
                "AURA.forward_and_adapt called WITHOUT labels — "
                "falling back to pseudo-labels. Pass true labels for supervised mode."
            )

        # Determine how many samples to use for adaptation (from config)
        num_adapt_samples = getattr(self.cfg.AURA, "NUM_ADAPT_SAMPLES", -1)
        if num_adapt_samples > 0:
            num_updates = min(num_adapt_samples, batch_size)
        else:
            num_updates = batch_size

        z_list = [z.clone() for z in self.z_list]
        cov_list = [c.clone() for c in self.cov_list]

        # ================================================================
        # Phase 1: Adaptation — update z/cov on the configured subset
        # ================================================================
        if getattr(self, "can_slice", False):
            import types
            # Cache the frozen head features for the adaptation subset only
            adapt_imgs = imgs_test[:num_updates]
            with torch.no_grad():
                z_frozen_adapt = self.head_fn(self.model, adapt_imgs)
            self.model.forward = types.MethodType(self.tail_fn, self.model)
            adapt_input = z_frozen_adapt
        else:
            adapt_input = imgs_test[:num_updates]

        try:
            for i in range(num_updates):
                _should_time = (
                    self._timing_enabled
                    and self._timing_sample_counter >= self._timing_warmup
                    and len(self._timing_results) < self._timing_target
                )
                if _should_time:
                    torch.cuda.synchronize()
                    _t0 = time.perf_counter()

                x_i = adapt_input[i:i+1]
                z_global = torch.cat(z_list)

                # Forward pass to get prediction for this sample
                y_pred_batch = self._obs_fn(
                    z_global, x_i, self.model,
                    self._A_tuple, self._phi_tuple,
                    self._meta_param_names_tuple, self._meta_shapes_tuple,
                    self._meta_latent_dims_tuple, self._meta_numels_tuple
                )
                y_pred_probs = F.softmax(y_pred_batch[0], dim=0)

                # Build one-hot observation from ground truth (or pseudo-label fallback)
                y = torch.zeros(self.num_classes, device=self.device)
                if labels is not None:
                    y[labels[i]] = 1.0
                else:
                    y[y_pred_probs.argmax()] = 1.0

                z_list, cov_list = self._aura_fc_update_step(
                    x_i, y, z_list, cov_list, y_pred_probs=y_pred_probs
                )

                if _should_time:
                    torch.cuda.synchronize()
                    self._timing_results.append(time.perf_counter() - _t0)
                self._timing_sample_counter += 1
        finally:
            if getattr(self, "can_slice", False):
                self.model.forward = self.original_forward

        # Persist the updated latent state
        self.z_list = [z.detach() for z in z_list]
        self.cov_list = [c.detach() for c in cov_list]

        # ================================================================
        # Phase 2: Evaluation — single batched forward on the FULL batch
        # ================================================================
        z_global_final = torch.cat(self.z_list)
        outputs = self._obs_fn(
            z_global_final, imgs_test, self.model,
            self._A_tuple, self._phi_tuple,
            self._meta_param_names_tuple, self._meta_shapes_tuple,
            self._meta_latent_dims_tuple, self._meta_numels_tuple
        )
        return outputs
