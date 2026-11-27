import unittest
from edgedeploy.core import *

class CompressionTests(unittest.TestCase):
    def test_pruning_keeps_shape(self):
        layer = nn.Linear(4, 2)
        prune.l1_unstructured(layer, 'weight', amount=.5)
        prune.remove(layer, 'weight')
        self.assertEqual(int((layer.weight == 0).sum()), 4)
        self.assertEqual(tuple(layer(torch.ones(3,4)).shape), (3,2))

    def test_distilled_training_updates(self):
        torch.manual_seed(42)
        model = network(4)
        before = model[0].weight.detach().clone()
        train(model, torch.rand(5,64), torch.tensor([0,1,2,3,4]), 1, teacher=network(8).eval())
        self.assertFalse(torch.equal(before, model[0].weight))
