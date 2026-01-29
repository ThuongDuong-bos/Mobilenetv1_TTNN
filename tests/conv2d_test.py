import ttnn
import torch
import torch.nn as nn
from tests.ttnn.utils_for_testing import assert_with_pcc
from mobilenet.tt.blocks import TtConv2D
from mobilenet.tt.model_preprocessing import create_mobilenetv1_model_parameters

# Device Setup
device_params = {"l1_small_size": 24576}
device = ttnn.CreateDevice(device_id=0, **device_params)
torch.manual_seed(0)

# Input Parameters
batch_size = 2
in_channels = 32
input_height = 122
input_width = 122
out_channels = 32
kernel_height = 3
kernel_width = 3

# Prepare Tensors for TTNN
# Input: NCHW -> NHWC (TTNN format)
input_shape_nchw = [batch_size, in_channels, input_height, input_width]
torch_input_nchw = torch.randn(input_shape_nchw, dtype=torch.bfloat16)
torch_input_nhwc = torch.permute(torch_input_nchw, (0, 2, 3, 1))
ttnn_input = ttnn.from_torch(torch_input_nhwc, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

# Weight: [out_channels, in_channels, kernel_h, kernel_w]
weight_shape = [out_channels, in_channels // in_channels, kernel_height, kernel_width]
torch_weight = torch.randn(weight_shape, dtype=torch.bfloat16)
ttnn_weight = ttnn.from_torch(torch_weight, ttnn.bfloat16, device=device)
# ttnn_weight = ttnn.to_memory_config(ttnn_weight, ttnn.DRAM_MEMORY_CONFIG)

# Bias: [1, 1, 1, out_channels]
bias_shape = [1, 1, 1, out_channels]
torch_bias = torch.randn(bias_shape, dtype=torch.bfloat16)
ttnn_bias = ttnn.from_torch(torch_bias, ttnn.bfloat16)

# TTNN Conv2d
conv_config = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16)

# [ttnn_output_on_device, [out_height, out_width]] = ttnn.conv2d(
#     input_tensor=ttnn_input,
#     weight_tensor=ttnn_weight,
#     in_channels=in_channels,
#     out_channels=out_channels,
#     device=device,
#     bias_tensor=ttnn_bias,
#     kernel_size=(kernel_height, kernel_width),
#     batch_size=batch_size,
#     input_height=input_height,
#     input_width=input_width,
#     return_output_dim=True,
# )

state_dict = torch.load("model0.pth", map_location="cpu")
# ttnn_state_dict = convert_model_to_ttnn(state_dict, device=device)
ttnn_state_dict = create_mobilenetv1_model_parameters(state_dict, device=device)
ttnn_weight = ttnn_state_dict['ds0.dw.weight']

[ttnn_output_on_device, [out_height, out_width]] = ttnn.conv2d(
            input_tensor=ttnn_input,
            weight_tensor=ttnn_weight,
            bias_tensor=ttnn_bias,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(kernel_height, kernel_width),
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=in_channels,
            # memory_config=mem_cfg,
            device=device,
            batch_size=batch_size,
            input_height=input_height,
            input_width=input_width,
            conv_config=conv_config,
            slice_config=None,
            return_output_dim=True,
            dtype=ttnn.bfloat16,
        )

# Convert TTNN output back to PyTorch (NHWC -> NCHW)
ttnn_output = ttnn.from_device(ttnn_output_on_device)
ttnn_output_torch = ttnn.to_torch(ttnn_output)
ttnn_output_nchw = ttnn_output_torch.reshape(batch_size, out_height, out_width, out_channels)
ttnn_output_nchw = torch.permute(ttnn_output_nchw, (0, 3, 1, 2))

print(f"TTNN output shape: {ttnn_output_nchw.shape}")

# PyTorch Conv2d (for comparison)
pytorch_conv = nn.Conv2d(
    in_channels=in_channels,
    out_channels=out_channels,
    kernel_size=(kernel_height, kernel_width),
    bias=True,
    groups=in_channels
)

# Copy weights and bias from TTNN
pytorch_conv.weight = nn.Parameter(torch_weight.to(torch.float32))
pytorch_conv.bias = nn.Parameter(torch_bias.reshape(-1).to(torch.float32))

pytorch_output = pytorch_conv(torch_input_nchw.to(torch.float32))

print(f"PyTorch output shape: {pytorch_output.shape}")

# Validation
assert_with_pcc(pytorch_output, ttnn_output_nchw)
print("✓ TTNN conv2d matches PyTorch conv2d!")