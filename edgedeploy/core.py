import copy
import io
import platform
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def network(width):
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 10))

def train(model, x, y, epochs, teacher=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        if teacher is not None:
            with torch.no_grad():
                targets = torch.softmax(teacher(x) / 2, dim=1)
            loss = .5 * loss + .5 * 4 * nn.functional.kl_div(torch.log_softmax(logits / 2, dim=1), targets, reduction='batchmean')
        loss.backward()
        optimizer.step()
    return model.eval()

def measure(model, x, y, repeats):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    sample = x[:1]
    with torch.inference_mode():
        accuracy = float((model(x).argmax(1) == y).float().mean())
        for _ in range(20):
            model(sample)
        timings = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            model(sample)
            timings.append((time.perf_counter_ns() - start) / 1e6)
    return {'accuracy': accuracy, 'state_dict_bytes': len(buffer.getvalue()), 'batch_size': 1,
            'latency_ms_p50': float(np.percentile(timings, 50)), 'latency_ms_p95': float(np.percentile(timings, 95)),
            'serial_samples_per_second': 1000 / float(np.mean(timings))}

def run(data):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    digits = load_digits()
    xt, xe, yt, ye = train_test_split(digits.data / 16., digits.target, test_size=.25, stratify=digits.target, random_state=42)
    xt, xe = torch.tensor(xt, dtype=torch.float32), torch.tensor(xe, dtype=torch.float32)
    yt, ye = torch.tensor(yt), torch.tensor(ye)
    teacher = train(network(64), xt, yt, data['epochs'])
    quantized = torch.ao.quantization.quantize_dynamic(copy.deepcopy(teacher), {nn.Linear}, dtype=torch.qint8)
    pruned = copy.deepcopy(teacher)
    for layer in pruned:
        if isinstance(layer, nn.Linear):
            prune.l1_unstructured(layer, name='weight', amount=.5)
            prune.remove(layer, 'weight')
    student = train(network(16), xt, yt, data['epochs'], teacher=teacher)
    candidates = {'fp32': teacher, 'int8': quantized, 'pruned_dense': pruned, 'student': student}
    report = {name: measure(model, xe, ye, data['repeats']) for name, model in candidates.items()}
    return {'dataset': 'sklearn bundled digits', 'hardware': platform.processor(), 'platform': platform.platform(),
            'torch_version': torch.__version__, 'threads': 1, 'warmup': 20, 'timed_repeats': data['repeats'],
            'measurement': 'CPU batch-one forward only; excludes preprocessing; dense serialized state_dict size, no peak RAM claim',
            'candidates': report}
