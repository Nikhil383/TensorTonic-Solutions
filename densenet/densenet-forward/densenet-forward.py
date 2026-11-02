import torch
import torch.nn.functional as F

def densenet_forward(x: torch.Tensor, weights: dict, growth_rate: int,
                     eps: float = 1e-5) -> torch.Tensor:
    def bn_relu(values, gamma, beta, mean, variance):
        channels = values.shape[1]
        normalized = gamma.view(1, channels, 1, 1) * (values - mean.view(1, channels, 1, 1)) / torch.sqrt(variance.view(1, channels, 1, 1) + eps) + beta.view(1, channels, 1, 1)
        return F.relu(normalized)

    def run_block(values, block):
        features = [values]
        for layer in block:
            current = torch.cat(features, dim=1)
            added = F.conv2d(bn_relu(current, layer["bn_gamma"], layer["bn_beta"], layer["bn_mean"], layer["bn_var"]), layer["conv_weight"], bias=None, padding=1)
            features.append(added.reshape(added.shape[0], growth_rate, added.shape[2], added.shape[3]))
        return torch.cat(features, dim=1)

    features = F.conv2d(x, weights["stem_conv"], bias=None, padding=1)
    for index, block in enumerate(weights["blocks"]):
        features = run_block(features, block)
        if index < len(weights["blocks"]) - 1:
            transition = weights["transitions"][index]
            features = bn_relu(features, transition["bn_gamma"], transition["bn_beta"], transition["bn_mean"], transition["bn_var"])
            features = F.conv2d(features, transition["conv_weight"], bias=None)
            features = F.avg_pool2d(features, kernel_size=2, stride=2)
    features = bn_relu(features, weights["final_bn_gamma"], weights["final_bn_beta"], weights["final_bn_mean"], weights["final_bn_var"])
    pooled = features.mean(dim=(2, 3))
    return pooled @ weights["fc_weight"].T + weights["fc_bias"]