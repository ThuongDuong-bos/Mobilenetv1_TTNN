import torch
import ttnn

from mobilenet.tt.blocks import TtConv2D, TtDWSeparable
from mobilenet.tt.model_preprocessing import convert_model_to_ttnn
from loguru import logger

torch.manual_seed(0)
device = ttnn.open_device(device_id=0, l1_small_size=8192)

x_torch = torch.randn(1, 32, 244, 244)
x_ttnn = ttnn.from_torch(x_torch.permute(0,2,3,1), dtype=ttnn.bfloat16, device=device)

state_dict = torch.load("model0.pth")
ttnn_state_dict = convert_model_to_ttnn(state_dict, device=device)

dw1 = TtDWSeparable(
    state_dict=ttnn_state_dict,
    idx = 0,
    in_channels=32,
    out_channels=64,
    stride=1,
    device=device
)

dw2 = TtDWSeparable(
    state_dict=ttnn_state_dict,
    idx = 1,
    in_channels=64,
    out_channels=128,
    stride=1,
    device=device
)

dw3 = TtDWSeparable(
    state_dict=ttnn_state_dict,
    idx = 2,
    in_channels=128,
    out_channels=256,
    stride=1,
    device=device
)

# dw4 = TtDWSeparable(
#     state_dict=ttnn_state_dict,
#     idx = 3,
#     in_channels=256,
#     out_channels=512,
#     stride=1,
#     device=device
# )

# dw5 = TtDWSeparable(
#     state_dict=ttnn_state_dict,
#     idx = 4,
#     in_channels=512,
#     out_channels=1024,
#     stride=1,
#     device=device
# )

# y_ttnn = dw5(dw4(dw3(dw2(dw1(x_ttnn)))))
y_ttnn = dw3(dw2(dw1(x_ttnn)))
print(y_ttnn.shape)