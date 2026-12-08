import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR

import models
import mnist
import cifar
#import tt

class nnParams:
    def __init__(self):
        self.batch_size = 64
        self.test_batch_size = 1000
        self.epochs = 10
        self.lr = 1.0
        self.gamma = 0.7
        self.seed = 1
        self.loginterval = 10

def main():
    # Training settings

    params = nnParams()

    device = torch.accelerator.current_accelerator()
    #torch.set_num_threads(12)
    #device = torch.device("cpu")

    paramslist = []
    for i in range(10):
        paramslist.append(nnParams())
    paramslist[0].epochs = 5
    paramslist[0].gamma = 0.7
    paramslist[0].lr = 0.001

    paramslist[1].epochs = 10
    paramslist[1].gamma = 0.7
    paramslist[1].lr = 0.001

    paramslist[2].epochs = 20
    paramslist[2].gamma = 0.7
    paramslist[2].lr = 0.001

    paramslist[3].epochs = 10
    paramslist[3].gamma = 0.7
    paramslist[3].lr = 0.0001

    paramslist[4].epochs = 10
    paramslist[4].gamma = 0.7
    paramslist[4].lr = 0.01

    paramslist[5].epochs = 10
    paramslist[5].gamma = 0.1
    paramslist[5].lr = 0.001

    paramslist[6].epochs = 10
    paramslist[6].gamma = 0.7
    paramslist[6].lr = 0.001

    paramslist[7].epochs = 10
    paramslist[7].gamma = 1.2
    paramslist[7].lr = 0.001

    paramslist[8].epochs = 1
    paramslist[8].gamma = 0.5
    paramslist[8].lr = 0.001

    paramslist[9].epochs = 50
    paramslist[9].gamma = 0.5
    paramslist[9].lr = 0.0001


    file = open("logi.txt", "w")

    for params in paramslist:
        print("MNIST - 1")
        model = models.Net1_mnist().to(device)
        correct = mnist.mnist(params, model, device)
        file.write("model: mnist 1 accuracy: {:2.2f}% epochs={:d} lr={:f} gamma={:f}\r\n".format(correct, params.epochs, params.lr, params.gamma))
        file.flush()

    for params in paramslist:
        print("MNIST - 2")
        model = models.Net2_mnist().to(device)
        correct = mnist.mnist(params, model, device)
        file.write("model: mnist 2 accuracy: {:2.2f}% epochs={:d} lr={:f} gamma={:f}\r\n".format(correct, params.epochs, params.lr, params.gamma))
        file.flush()

    for params in paramslist:
        print("MNIST - 3")
        model = models.Net3_mnist().to(device)
        correct = mnist.mnist(params, model, device)
        file.write("model: mnist 3 accuracy: {:2.2f}% epochs={:d} lr={:f} gamma={:f}\r\n".format(correct, params.epochs, params.lr, params.gamma))
        file.flush()

    for params in paramslist:
        print("CIFAR - 1")
        model = models.Net1_cifar().to(device)
        correct = cifar.cifar(params, model, device)
        file.write("model: cifar 1 accuracy: {:2.2f}% epochs={:d} lr={:f} gamma={:f}\r\n".format(correct, params.epochs, params.lr, params.gamma))
        file.flush()

    for params in paramslist:
        print("CIFAR - 2")
        model = models.Net2_cifar().to(device)
        correct = cifar.cifar(params, model, device)
        file.write("model: cifar 2 accuracy: {:2.2f}% epochs={:d} lr={:f} gamma={:f}\r\n".format(correct, params.epochs, params.lr, params.gamma))
        file.flush()

    for params in paramslist:
        print("CIFAR - 3")
        model = models.Net3_cifar().to(device)
        correct = cifar.cifar(params, model, device)
        file.write("model: cifar 3 accuracy: {:2.2f}% epochs={:d} lr={:f} gamma={:f}\r\n".format(correct, params.epochs, params.lr, params.gamma))
        file.flush()

    file.close()


if __name__ == '__main__':
    main()
