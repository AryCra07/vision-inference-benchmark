import argparse
import sys

import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from utils import *



def eval_acc(args, model, val_loader, preprocess, device):
    model.eval()
    n_sample = 0
    n_correct = 0
    with torch.no_grad():
        for step, (x_batch, y_batch) in enumerate(val_loader):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            output = model(preprocess(x_batch))
            pred = output.max(dim=1)[1]

            n_sample += x_batch.size(0)
            n_correct += (pred == y_batch).sum().item()

    acc = n_correct / max(1, n_sample)
    return acc


def train(args, model, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    step_size = max(1, int(args.train_epochs / 4))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)

    preprocess, _ = get_norm(args.dataset)

    train_loader, val_loader = get_data_loader(
        args.dataset,
        batch_size=args.batch_size,
        test=False,
        seed=args.seed,
        max_samples=args.max_samples,
    )

    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(args.train_epochs):
        model.train()

        for step, (x_batch, y_batch) in enumerate(train_loader):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            output = model(preprocess(x_batch))
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()

            pred = output.max(dim=1)[1]
            acc = (pred == y_batch).sum().item() / x_batch.size(0)

            if step % 10 == 0:
                sys.stdout.write(
                    '\repoch {:3}, step: {:4}, loss: {:.4f}, acc: {:.4f}'.format(
                        epoch, step, loss.item(), acc
                    )
                )
                sys.stdout.flush()

        val_acc = eval_acc(args, model, val_loader, preprocess, device)
        print('\nEpoch {:3} validation acc: {:.4f}'.format(epoch, val_acc))

        scheduler.step()

    print('Training is finished.')


def test(args, model, device):
    model.eval()

    preprocess, _ = get_norm(args.dataset)

    test_loader = get_data_loader(
        args.dataset,
        batch_size=args.batch_size,
        test=True,
        seed=args.seed,
        max_samples=args.max_samples,
    )

    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(args.test_epochs):
        with torch.no_grad():
            n_sample = 0
            n_correct = 0
            running_loss = 0.0

            for step, (x_batch, y_batch) in enumerate(test_loader):
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)

                output = model(preprocess(x_batch))
                loss = criterion(output, y_batch)

                pred = output.max(dim=1)[1]

                n_sample += x_batch.size(0)
                n_correct += (pred == y_batch).sum().item()
                running_loss += loss.item() * x_batch.size(0)

                if step % 10 == 0:
                    avg_loss = running_loss / max(1, n_sample)
                    acc = n_correct / max(1, n_sample)
                    sys.stdout.write(
                        '\repoch {:3}, step: {:4}, loss: {:.4f}, acc: {:.4f}'.format(
                            epoch, step, avg_loss, acc
                        )
                    )
                    sys.stdout.flush()

            acc = n_correct / max(1, n_sample)
            avg_loss = running_loss / max(1, n_sample)

            print('\nTEST Epoch {:3} loss: {:.4f}, acc: {:.4f}'.format(epoch, avg_loss, acc))

    print('Testing is finished.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch ImageNet Training/Test Harness')
    parser.add_argument('--dataset', default='imagenet', help='dataset')
    parser.add_argument('--network', default='ShuffleNet', help='network structure')
    parser.add_argument('--lr', default=1e-9, type=float, help='learning rate')
    parser.add_argument('--gpu', default='0', help='gpu id')
    parser.add_argument('--input_size', type=int, default=224, help='input size of the images')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--max_samples', type=int, default=None, help='optional cap on dataset size for smoke tests')
    parser.add_argument('--train_epochs', type=int, default=100, help='training epochs')
    parser.add_argument('--test_epochs', type=int, default=1, help='testing epochs')
    parser.add_argument('--seed', type=int, default=123, help='seed index')
    parser.add_argument('--phase', default='train', choices=['train', 'test'], help='running mode')

    args = parser.parse_args()

    if args.dataset == 'imagenet':
        args.input_size = 224

    if torch.cuda.is_available():
        cudnn.benchmark = True

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    torch.manual_seed(args.seed)

    model = prepare_for_model(args, device).to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    if args.phase == 'train':
        train(args, model, device)

    elif args.phase == 'test':
        test(args, model, device)

    else:
        raise Exception('Invalid Phase')
