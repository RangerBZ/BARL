import torch

tensors = [torch.tensor([1, 2]), torch.tensor([3])]
padded = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_side='right')
print(padded)
