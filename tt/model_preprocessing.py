import ttnn
import torch
from loguru import logger

def convert_model_to_ttnn(state_dict, device=None):
    """
    Convert a PyTorch model's state dictionary to TT-NN format.

    Args:
        state_dict: PyTorch model state dictionary containing weights and biases

    Returns:
        dict: State dictionary with tensors converted to TT-NN format
    """
    ttnn_state_dict = {}
    logger.info(f"Converting model to TT-NN format")

    # Convert each tensor in the state dictionary to TT-NN format
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            value = value.to(torch.bfloat16)

            if key.endswith("weight") and (key.startswith("conv") or ".dw." in key or ".pw." in key):
                tt = ttnn.from_torch(value, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device)  
            else:
                tt = ttnn.from_torch(value, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)      

            # BN tensors: reshape [C] -> [1, C, 1, 1]
            if (key.startswith("bn") or ".bn" in key) and len(tt.shape) == 1:  
                C = tt.shape[0]
                tt = ttnn.reshape(tt, [1, C, 1, 1])

            tt = ttnn.to_memory_config(tt, ttnn.DRAM_MEMORY_CONFIG)
            ttnn_state_dict[key] = tt
        elif isinstance(value, torch.Size):
            # Convert PyTorch Size objects to TT-NN Size objects
            ttnn_state_dict[key] = ttnn.Size(value)

    return ttnn_state_dict


def create_mobilenetv1_model_parameters(state_dict, device=None):
    """
    convert_model_to_ttnn func with Conv+BN folding.

    Name-based Conv+BN folding for this naming scheme:
      - conv0.weight  + bn0.*      -> fold into conv0.(weight,bias)
      - dsX.dw.weight + dsX.bn1.*  -> fold into dsX.dw.(weight,bias)
      - dsX.pw.weight + dsX.bn2.*  -> fold into dsX.pw.(weight,bias)

    Notes:
      - bn.eps is not available in state_dict, uses default_bn_eps=1e-5
    """
    ttnn_state_dict = {}
    logger.info("Converting model to TT-NN format")

    fused_keys = set()
    default_bn_eps = 1e-5

    for key, value in state_dict.items():
        if key in fused_keys:
            continue

        if isinstance(value, torch.Tensor) and key.endswith(".weight"):
            # Find BN prefix match this conv weight key
            bn_prefix = None
            conv_weight_key = key
            conv_bias_key = key[:-len(".weight")] + ".bias"

            if key == "conv0.weight":
                # conv0.weight <-> bn0.*
                bn_prefix = "bn0"

            elif key.endswith(".dw.weight"):
                # dsX.dw.weight <-> dsX.bn1.*
                base = key[:-len(".dw.weight")]
                bn_prefix = f"{base}.bn1"

            elif key.endswith(".pw.weight"):
                # dsX.pw.weight <-> dsX.bn2.*
                base = key[:-len(".pw.weight")]
                bn_prefix = f"{base}.bn2"

            # Check BN params exist and fold
            if bn_prefix is not None:
                bn_weight_key = f"{bn_prefix}.weight"
                bn_bias_key = f"{bn_prefix}.bias"
                bn_mean_key = f"{bn_prefix}.running_mean"
                bn_var_key = f"{bn_prefix}.running_var"
                bn_nbt_key = f"{bn_prefix}.num_batches_tracked"

                has_bn = (
                    bn_weight_key in state_dict and
                    bn_bias_key in state_dict and
                    bn_mean_key in state_dict and
                    bn_var_key in state_dict
                )

                if has_bn:
                    conv_weight = state_dict[conv_weight_key]                    # W: [O,I,kH,kW]
                    conv_bias = state_dict.get(conv_bias_key, None)              # b: [O] or None (likely None)

                    scale = state_dict[bn_weight_key]
                    shift = state_dict[bn_bias_key]
                    running_mean = state_dict[bn_mean_key]
                    running_var = state_dict[bn_var_key]
                    eps = default_bn_eps

                    # Fold BN into Conv
                    m = scale / torch.sqrt(running_var + eps)                    # [O]
                    folded_weight = conv_weight * m[:, None, None, None]         # [O,I,kH,kW]

                    offset = shift - running_mean * m                            # [O]
                    if conv_bias is None:
                        folded_bias = offset                                     # [O]
                    else:
                        folded_bias = conv_bias * m + offset                     # [O]

                    folded_bias = folded_bias.reshape(1, 1, 1, -1)               # [1,1,1,O]

                    # Convert to TTNN
                    folded_weight = folded_weight.to(torch.bfloat16)          
                    w_tt = ttnn.from_torch(folded_weight, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
                    w_tt = ttnn.to_memory_config(w_tt, ttnn.DRAM_MEMORY_CONFIG)

                    folded_bias = folded_bias.to(torch.bfloat16)               
                    b_tt = ttnn.from_torch(folded_bias, layout=ttnn.TILE_LAYOUT, device=device)
                    b_tt = ttnn.to_memory_config(b_tt, ttnn.DRAM_MEMORY_CONFIG)

                    ttnn_state_dict[conv_weight_key] = w_tt
                    ttnn_state_dict[conv_bias_key] = b_tt

                    # Mark conv+bn keys as fused so they won't be converted again
                    fused_keys.add(conv_weight_key)
                    if conv_bias_key in state_dict:
                        fused_keys.add(conv_bias_key)

                    fused_keys.add(bn_weight_key)
                    fused_keys.add(bn_bias_key)
                    fused_keys.add(bn_mean_key)
                    fused_keys.add(bn_var_key)
                    if bn_nbt_key in state_dict:
                        fused_keys.add(bn_nbt_key)

                    continue

        if isinstance(value, torch.Tensor):
            value = value.to(torch.bfloat16)  

            if key.endswith("weight") and (key.startswith("conv") or key.endswith(".dw.weight") or key.endswith(".pw.weight")):
                tt = ttnn.from_torch(value, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)  
            else:
                tt = ttnn.from_torch(value, layout=ttnn.TILE_LAYOUT, device=device)     

            tt = ttnn.to_memory_config(tt, ttnn.DRAM_MEMORY_CONFIG)
            ttnn_state_dict[key] = tt

        elif isinstance(value, torch.Size):
            ttnn_state_dict[key] = ttnn.Size(value)

    return ttnn_state_dict
