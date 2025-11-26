# Copyright (c) 2023, Tri Dao, Albert Gu.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn

try:
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
except ImportError:
    selective_state_update = None

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

# from mamba_ssm.ops.flops import flops_selective_scan_fn
from timm.models.layers import DropPath

import torch.utils.checkpoint as cp


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        num_points=4,
        dual_scan=False,
        deformable=True,
        cross_posembed=None,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.num_points = num_points
        self.dual_scan = dual_scan
        self.deformable = deformable
        self.cross_posembed = cross_posembed
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.dt_init = dt_init
        self.dt_scale = dt_scale
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_init_floor = dt_init_floor
        self.layer_idx = layer_idx

        self.conv1d_list = nn.ModuleList()
        self.x_proj_list = nn.ModuleList()
        self.dt_proj_list = nn.ModuleList()
        self.out_proj_list = nn.ModuleList()
        self.A_log_list = nn.ParameterList()
        self.D_list = nn.ParameterList()
        
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        
        if self.deformable:
            self.sampling_offset_list = nn.ModuleList()
            self.point_proj_list = nn.ModuleList()

        # S4D real initialization
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True  # Don't use this for weight decay
        

        # D "skip" parameter
        D = torch.ones(self.d_inner, device=device)  # Keep in fp32
        D = nn.Parameter(D)
        D._no_weight_decay = True
        
        self.act = nn.SiLU()

        for i in range(2 if dual_scan else 1):
            self.conv1d_list.append(
                nn.Conv1d(
                    in_channels=self.d_inner,
                    out_channels=self.d_inner,
                    bias=conv_bias,
                    kernel_size=d_conv,
                    groups=self.d_inner,
                    padding=d_conv - 1,
                    **factory_kwargs,
                )
            )
            self.x_proj_list.append(
                nn.Linear(
                    self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
                )
            )
            self.dt_proj_list.append(
                nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            )
            
            self.A_log_list.append(A_log.clone())
            self.D_list.append(D.clone())
            
            if self.deformable:
                self.sampling_offset_list.append(nn.Linear(self.d_inner, num_points * 2, **factory_kwargs))
                self.point_proj_list.append(nn.Conv1d(num_points * self.d_model, 2 * d_state, kernel_size=1, **factory_kwargs))
                self.thetas = torch.arange(self.num_points, dtype=torch.float32) * (2.0 * math.pi / self.num_points)
        
        self.init_weights()
            

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = self.dt_rank ** -0.5 * self.dt_scale
        for i in range(2 if self.dual_scan else 1):
            dt_proj = self.dt_proj_list[i]
            if self.dt_init == "constant":
                nn.init.constant_(dt_proj.weight, dt_init_std)
            elif self.dt_init == "random":
                nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
            else:
                raise NotImplementedError

            # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
            dt = torch.exp(
                torch.rand(self.d_inner) * (math.log(self.dt_max) - math.log(self.dt_min))
                + math.log(self.dt_min)
            ).clamp(min=self.dt_init_floor)
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            with torch.no_grad():
                dt_proj.bias.copy_(inv_dt)
            # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
            dt_proj.bias._no_reinit = True
            
            # if self.deformable:
            #     radius = 3.0
            #     sampling_offset = self.sampling_offset_list[i]
            
            #     thetas = torch.arange(self.num_points, dtype=torch.float32) * (2.0 * math.pi / self.num_points)
            #     grid_init = torch.stack([thetas.cos(), thetas.sin()], -1) * radius  # (num_points, 2)
            #     nn.init.constant_(sampling_offset.weight, 0.)
            #     sampling_offset.bias.data = grid_init.view(-1)

    def mamba_inner(self, xz, feats, ref_pts, reference_radius, i=0):
        """
        xz: (B, 2 * D, L)
        feats: (B, D, H, W)
        ref_pts: (B, L, num_points, 2)
        Returns: (B, D, L)
        """
        seqlen = xz.shape[-1]

        A = -torch.exp(self.A_log_list[i].float())
        
        x, z = xz.chunk(2, dim=1)
        # Compute short convolution
        x = self.act(self.conv1d_list[i](x)[..., :seqlen])
        # We're careful here about the layout, to avoid extra transposes.
        # We want dt to have d as the slowest moving dimension
        # and L as the fastest moving dimension, since those are what the ssm_scan kernel expects.
        x_dbl = self.x_proj_list[i](rearrange(x, "b d l -> (b l) d"))  # (bl d)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj_list[i].weight @ dt.t()
        dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        if self.deformable and feats is not None:
            sampling_offsets = rearrange(
                self.sampling_offset_list[i](rearrange(x, "b d l -> (b l) d")),
                "(b l) (n xy) -> b l n xy", l=seqlen, xy=2
            )
            unit_circle = torch.stack([self.thetas.cos(), self.thetas.sin()], -1).to(feats.device)  # (num_points, 2)
            sampling_offsets += reference_radius[:, :, None, None].repeat(1, 1, self.num_points, 2) * unit_circle  # (B, T, num_points, 2)
            sampling_indices = ref_pts[:, :, None, :] + sampling_offsets  # (B, T, num_points, 2)

            height, width = feats.shape[2], feats.shape[3]  # feats[B, D, H, W]
            grid = 2.0 * sampling_indices / torch.tensor([height - 1, width - 1], device=feats.device) - 1.0
            feats_sample = F.grid_sample(
                feats,
                grid,
                mode='bilinear',
                padding_mode='border',
            )

            if self.cross_posembed is not None:
                sampling_pos_embed = rearrange(
                    self.cross_posembed(rearrange(sampling_indices, 'b l n d -> b (l n) d')),
                    'b d (l n) -> b d l n', l=seqlen
                    )
                feats_sample = feats_sample + sampling_pos_embed  # (B, D, T, num_points)

            P = self.point_proj_list[i](rearrange(feats_sample, "b d l n -> b (n d) l"))  # (B, 2 * d_state, T)
            P_B, P_C = torch.split(P, [self.d_state, self.d_state], dim=1)
            B = B + P_B  # (B, d_state, T)
            C = C + P_C  # (B, d_state, T)
        y = selective_scan_fn(
            x,
            dt,
            A,
            B,
            C,
            self.D_list[i].float(),
            z=z,
            delta_bias=self.dt_proj_list[i].bias.float(),
            delta_softplus=True
        )

        return y

    def forward(self, hidden_states, feats=None, ref_pts=None, reference_radius=None):
        """
        hidden_states: (B, L, D)
        Returns: same shape as hidden_states
        """
        batch, seqlen, dim = hidden_states.shape

        # We do matmul and transpose BLH -> HBL at the same time
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        y = self.mamba_inner(
            xz,
            feats,
            ref_pts,
            reference_radius,
            i=0
        )
        
        if self.dual_scan:
            y_b = self.mamba_inner(
                xz.flip(-1),
                feats,
                ref_pts.flip(1) if feats is not None else None,
                reference_radius.flip(1) if feats is not None else None,
                i=1
            )
            y += y_b.flip(-1)

        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)
        return out

    def step(self, hidden_states, conv_state, ssm_state):
        dtype = hidden_states.dtype
        assert hidden_states.shape[1] == 1, "Only support decoding with 1 token at a time for now"
        xz = self.in_proj(hidden_states.squeeze(1))  # (B 2D)
        x, z = xz.chunk(2, dim=-1)  # (B D)

        # Conv step
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))  # Update state (B D W)
        conv_state[:, :, -1] = x
        x = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1)  # (B D)
        if self.conv1d.bias is not None:
            x = x + self.conv1d.bias
        x = self.act(x).to(dtype=dtype)

        x_db = self.x_proj(x)  # (B dt_rank+2*d_state)
        dt, B, C = torch.split(x_db, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        # Don't add dt_bias here
        dt = F.linear(dt, self.dt_proj.weight)  # (B d_inner)
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # SSM step
        if selective_state_update is None:
            # Discretize A and B
            dt = F.softplus(dt + self.dt_proj.bias.to(dtype=dt.dtype))
            dA = torch.exp(torch.einsum("bd,dn->bdn", dt, A))
            dB = torch.einsum("bd,bn->bdn", dt, B)
            ssm_state.copy_(ssm_state * dA + rearrange(x, "b d -> b d 1") * dB)
            y = torch.einsum("bdn,bn->bd", ssm_state.to(dtype), C)
            y = y + self.D.to(dtype) * x
            y = y * self.act(z)  # (B D)
        else:
            y = selective_state_update(
                ssm_state, x, dt, A, B, C, self.D, z=z, dt_bias=self.dt_proj.bias, dt_softplus=True
            )

        out = self.out_proj(y)
        return out.unsqueeze(1), conv_state, ssm_state

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_conv, device=device, dtype=conv_dtype
        )
        ssm_dtype = self.dt_proj.weight.dtype if dtype is None else dtype
        # ssm_dtype = torch.float32
        ssm_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_state, device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        assert self.layer_idx is not None
        if self.layer_idx not in inference_params.key_value_memory_dict:
            batch_shape = (batch_size,)
            conv_state = torch.zeros(
                batch_size,
                self.d_model * self.expand,
                self.d_conv,
                device=self.conv1d.weight.device,
                dtype=self.conv1d.weight.dtype,
            )
            ssm_state = torch.zeros(
                batch_size,
                self.d_model * self.expand,
                self.d_state,
                device=self.dt_proj.weight.device,
                dtype=self.dt_proj.weight.dtype,
                # dtype=torch.float32,
            )
            inference_params.key_value_memory_dict[self.layer_idx] = (conv_state, ssm_state)
        else:
            conv_state, ssm_state = inference_params.key_value_memory_dict[self.layer_idx]
            # TODO: What if batch size changes between generation, and we reuse the same states?
            if initialize_states:
                conv_state.zero_()
                ssm_state.zero_()
        return conv_state, ssm_state


class Block(nn.Module):
    def __init__(self,
                 d_model,
                 d_state=16,
                 d_conv=4,
                 expand=2,
                 drop_path=0.,
                 post_norm=True,
                 with_cp=False,
                 num_points=4,
                 dual_scan=False,
                 deformable=True,
                 cross_posembed=None,
                 norm_fn=nn.LayerNorm,
                 **kwargs):
        super().__init__()
        self.mamba = Mamba(
            # This module uses roughly 3 * expand * d_model^2 parameters
            d_model=d_model,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
            num_points=num_points,  # Number of points for deformable mamba
            dual_scan=dual_scan,  # Whether to use dual scan
            deformable=deformable,  # Whether to use deformable mamba
            cross_posembed=cross_posembed,  # Cross mamba positional embedding
        )
        self.norm = norm_fn(d_model)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.post_norm = post_norm
        self.with_cp = with_cp

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            x_dict = x.copy()
            x = x_dict['feats']
            def tmp(input):
                x_dict.update({'feats': input})
                return x_dict
        elif isinstance(x, torch.Tensor):
            tmp = lambda input: input
        else:
            raise ValueError("x must be a tensor or a dict")
        
        if self.post_norm:
            if self.with_cp:
                x_out = cp.checkpoint(self.mamba, x, *args, **kwargs)
                x = x + self.drop_path(self.norm(tmp(x_out)))
            else:
                x = x + self.drop_path(self.norm(tmp(self.mamba(x, *args, **kwargs))))
        else:
            if self.with_cp:
                x = self.norm(tmp(x))
                x_out = cp.checkpoint(self.mamba, x, *args, **kwargs)
                x = x + self.drop_path(x_out)
            else:
                x = x + self.drop_path(self.mamba(self.norm(tmp(x)), *args, **kwargs))
        return x



class MambaDecodeLayer(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        drop_path=0.,
        post_norm=True,
        with_cp=False,
        dropout=0.1,
        d_mlp=2048,
        num_points=4,
        dual_scan=False,
        deformable=True,
        self_posembed=None,
        cross_posembed=None,
        cross_only=True,
        norm_fn=nn.LayerNorm,
        **kwargs
    ):
        super().__init__()
        self.self_posembed = self_posembed
        self.cross_only = cross_only

        if not self.cross_only:
            assert deformable, "Without deformable, self mamba is same with cross mamba"
            self.self_mamba = Block(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                drop_path=drop_path,
                post_norm=post_norm,
                with_cp=with_cp,
                dual_scan=dual_scan,
                deformable=False,
                norm_fn=norm_fn,
                **kwargs
            )
            self.self_norm = norm_fn(d_model)
            self.self_dropout = nn.Dropout(dropout)

        self.cross_mamba = Block(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            drop_path=drop_path,
            post_norm=post_norm,
            with_cp=with_cp,
            num_points=num_points,
            dual_scan=dual_scan,
            deformable=deformable,
            cross_posembed=cross_posembed,
            norm_fn=norm_fn,
            **kwargs
        )
        self.cross_norm = norm_fn(d_model)
        self.cross_dropout = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_mlp, d_model)
        )
        self.mlp_dropout = nn.Dropout(dropout)
        self.mlp_norm = norm_fn(d_model)


    def with_pos_embed(self, tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, query, feats=None, ref_pts=None, reference_radius=None):
        if isinstance(query, dict):
            query_dict = query.copy()
            query = query_dict['feats']
            def tmp(input):
                query_dict.update({'feats': input})
                return query_dict
        elif isinstance(query, torch.Tensor):
            tmp = lambda input: input
        else:
            raise ValueError("query must be a tensor or a dict")
        
        if self.self_posembed is not None:
            query_pos_embed = self.self_posembed(ref_pts).transpose(1, 2)  # (B, D, L) -> (B, L, D)
        else:
            query_pos_embed = None
        
        if not self.cross_only:
            query2 = self.self_mamba(tmp(self.with_pos_embed(query, query_pos_embed)))
            query = query + self.self_dropout(query2)
            query = self.self_norm(tmp(query))

        query2 = self.cross_mamba(
            tmp(self.with_pos_embed(query, query_pos_embed)),
            feats,
            ref_pts,
            reference_radius
        )
        query = query + self.cross_dropout(query2)
        query = self.cross_norm(tmp(query))

        query2 = self.mlp(query)
        query = query + self.mlp_dropout(query2)
        query = self.mlp_norm(tmp(query))
        # if not self.cross_only:
        #     query_skip = query_dict['feats'].clone()
        #     query_dict['feats'] = self.with_pos_embed(query_dict['feats'], query_pos_embed)
        #     query2 = self.self_mamba(query_dict)
        #     query_dict['feats'] = query_skip + self.self_dropout(query2)
        #     query_dict['feats'] = self.self_norm(query['feats'] if isinstance(self.self_norm, nn.LayerNorm) else query_dict)

        # query_skip = query_dict['feats'].clone()
        # query_dict['feats'] = self.with_pos_embed(query_dict['feats'], query_pos_embed)
        # query2 = self.cross_mamba(
        #     query_dict,
        #     feats,
        #     ref_pts,
        #     reference_radius
        # )
        # query_dict['feats'] = query_skip + self.cross_dropout(query2)
        # query_dict['feats'] = self.cross_norm(query_dict['feats'] if isinstance(self.cross_norm, nn.LayerNorm) else query_dict)

        # query = query_dict['feats']
        # query2 = self.mlp(query)
        # query_dict['feats'] = query + self.mlp_dropout(query2)
        # query = self.mlp_norm(query_dict['feats'] if isinstance(self.mlp_norm, nn.LayerNorm) else query_dict)

        return query