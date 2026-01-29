import torch
import ttnn
import time

from tests.ttnn.utils_for_testing import assert_with_pcc

from mobilenet.tt.model_preprocessing import convert_model_to_ttnn, create_mobilenetv1_model_parameters
from mobilenet.reference.mobilenet_v1 import MobileNetV1 as TorchMobileNetV1  
from mobilenet.tt.mobilenetv1_ttnn import TtMobileNetV1    
from mobilenet.tt.configs import conv2d_config   

torch.manual_seed(0)

device = ttnn.open_device(device_id=0, l1_small_size=8 * 1024)

iter = 1
batch = 8

# Load weights
state_dict = torch.load("mobilenet/model0.pth", map_location="cpu")
# ttnn_state_dict = convert_model_to_ttnn(state_dict, device=device)
ttnn_state_dict = create_mobilenetv1_model_parameters(state_dict, device=device)

torch_model = TorchMobileNetV1(num_classes=1000)
torch_model.load_state_dict(state_dict, strict=True)
torch_model.eval()

tt_model = TtMobileNetV1(state_dict=ttnn_state_dict, conv2d_config=conv2d_config, device=device, batch_size=batch, num_classes=1000)


# Prepare input
N, C, H, W = batch, 3, 224, 224
x_torch = torch.randn(N, C, H, W, dtype=torch.float32)

x_ttnn = torch.permute(x_torch, (0, 2, 3, 1))
shard_config = ttnn.create_sharded_memory_config(  
    shape=(N, 224, 224, 3),  
    core_grid=ttnn.CoreGrid(x=4, y=4),  
    strategy=ttnn.ShardStrategy.HEIGHT,  
    orientation=ttnn.ShardOrientation.ROW_MAJOR,  
    use_height_and_width_as_shard_shape=False,  
)
x_ttnn = ttnn.from_torch(x_ttnn, dtype=ttnn.bfloat16, memory_config=shard_config, device=device)
breakpoint()

# Forward
torch_start = time.time() 
with torch.no_grad():
    y_ref = torch_model(x_torch)  # (N, num_classes)
torch_end = time.time()

for _ in range(iter):
    ttnn.synchronize_device(device)
    ttnn_start = time.time()
    y_ttnn = tt_model.forward(x_ttnn)  # (N, num_classes)
    ttnn.synchronize_device(device)
    ttnn_end = time.time()
    print(f"TTNN inference time: {(ttnn_end - ttnn_start):.4f} seconds")

# bring TT output to torch
y_ttnn_host = ttnn.from_device(y_ttnn)
y_tt = ttnn.to_torch(y_ttnn_host)


print("Torch output:", tuple(y_ref.shape))
print("TTNN  output:", tuple(y_tt.shape))

print(f"Torch inference time: {(torch_end - torch_start):.4f} seconds")
print(f"TTNN inference time: {(ttnn_end - ttnn_start):.4f} seconds")

# PCC check
print(assert_with_pcc(y_ref, y_tt))
print("✓ Full MobileNetV1 TTNN matches PyTorch (PCC)")
# ttnn.ReadDeviceProfiler(device)  
ttnn.close_device(device)