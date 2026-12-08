import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR

import tt

def cifar(params, model, device):

	torch.manual_seed(params.seed)

	transform=transforms.Compose([
		transforms.ToTensor(),
		transforms.Normalize((0.1307,), (0.3081,))
		])

	dataset_cifar_train = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
	dataset_cifar_test = datasets.CIFAR10('./data', train=False, transform=transform)

	train_kwargs = {'batch_size': params.batch_size}
	test_kwargs = {'batch_size': params.test_batch_size}
	accel_kwargs = {'num_workers': 1,
						'persistent_workers': True,
						'pin_memory': True,
						'shuffle': True}
	train_kwargs.update(accel_kwargs)
	test_kwargs.update(accel_kwargs)

	train_loader_cifar = torch.utils.data.DataLoader(dataset_cifar_train,**train_kwargs)
	test_loader_cifar = torch.utils.data.DataLoader(dataset_cifar_test, **test_kwargs)

	optimizer_cifar = optim.Adam(model.parameters(), lr=params.lr)
	scheduler_cifar = StepLR(optimizer_cifar, step_size=1, gamma=params.gamma)

	for epoch in range(1, params.epochs + 1):
		tt.train(10, model, device, train_loader_cifar, optimizer_cifar, epoch)
		correct = tt.test(model, device, test_loader_cifar)
		scheduler_cifar.step()

	return correct
