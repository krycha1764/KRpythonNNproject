import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR

class Net1_mnist(nn.Module):
	def __init__(self):
		super(Net1_mnist, self).__init__()
		self.fc1 = nn.Linear(784, 64)
		self.fc6 = nn.Linear(64, 10)

	def forward(self, x):
		x = torch.flatten(x, 1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.fc6(x)

		output = F.log_softmax(x, dim=1)
		return output

class Net2_mnist(nn.Module):
	def __init__(self):
		super(Net2_mnist, self).__init__()
		self.conv1 = nn.Conv2d(1, 32, 3, 1)
		self.conv2 = nn.Conv2d(32, 64, 3, 1)
		self.dropout1 = nn.Dropout(0.25)
		self.dropout2 = nn.Dropout(0.5)
		self.fc1 = nn.Linear(9216, 128)
		self.fc2 = nn.Linear(128, 10)

	def forward(self, x):
		x = self.conv1(x)
		x = F.relu(x)
		x = self.conv2(x)
		x = F.relu(x)
		x = F.max_pool2d(x, 2)
		x = self.dropout1(x)
		x = torch.flatten(x, 1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.dropout2(x)
		x = self.fc2(x)
		output = F.log_softmax(x, dim=1)
		return output

class Net3_mnist(nn.Module):
	def __init__(self):
		super(Net3_mnist, self).__init__()
		self.fc1 = nn.Linear(784, 256)
		self.fc2 = nn.Linear(256,256)
		self.fc3 = nn.Linear(256,256)
		self.fc4 = nn.Linear(256,128)
		self.fc5 = nn.Linear(128,64)
		self.fc6 = nn.Linear(64, 10)

	def forward(self, x):
		x = torch.flatten(x, 1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.fc2(x)
		x = F.relu(x)
		x = self.fc3(x)
		x = F.relu(x)
		x = self.fc4(x)
		x = F.relu(x)
		x = self.fc5(x)
		x = F.relu(x)
		x = self.fc6(x)

		output = F.log_softmax(x, dim=1)
		return output

class Net1_cifar(nn.Module):
	def __init__(self):
		super(Net1_cifar, self).__init__()
		self.fc1 = nn.Linear(3072, 64)
		self.fc6 = nn.Linear(64, 10)

	def forward(self, x):
		x = torch.flatten(x, 1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.fc6(x)

		output = F.log_softmax(x, dim=1)
		return output

class Net2_cifar(nn.Module):
	def __init__(self):
		super(Net2_cifar, self).__init__()
		self.conv1 = nn.Conv2d(3, 32, 3)
		self.conv2 = nn.Conv2d(32, 32, 3)
		self.fc1 = nn.Linear(25088, 4096)
		self.fc2 = nn.Linear(4096, 1024)
		self.fc3 = nn.Linear(1024, 64)
		self.fc6 = nn.Linear(64, 10)

	def forward(self, x):
		x = self.conv1(x)
		x = F.relu(x)
		x = self.conv2(x)
		x = torch.flatten(x, 1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.fc2(x)
		x = F.relu(x)
		x = self.fc3(x)
		x = F.relu(x)
		x = self.fc6(x)

		output = F.log_softmax(x, dim=1)
		return output

class Net3_cifar(nn.Module):
	def __init__(self):
		super(Net3_cifar, self).__init__()
		self.fc1 = nn.Linear(3072, 1024)
		self.fc2 = nn.Linear(1024,1024)
		self.fc3 = nn.Linear(1024,1024)
		self.fc4 = nn.Linear(1024,1024)
		self.fc5 = nn.Linear(1024,512)
		self.fc6 = nn.Linear(512, 10)

	def forward(self, x):
		x = torch.flatten(x, 1)
		x = self.fc1(x)
		x = F.relu(x)
		x = self.fc2(x)
		x = F.relu(x)
		x = self.fc3(x)
		x = F.relu(x)
		x = self.fc4(x)
		x = F.relu(x)
		x = self.fc5(x)
		x = F.relu(x)
		x = self.fc6(x)

		output = F.log_softmax(x, dim=1)
		return output
