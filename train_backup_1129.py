import numpy as np
import torch
import tqdm
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import load_data

def get_dataloaders(BATCH_SIZE=32, N_WORKERS=12):
    x_train, x_val, x_test, y_train, y_val, y_test = load_data()

    # to tensor form
    x_train_t = torch.tensor(x_train).permute(0, 2, 1)
    x_val_t = torch.tensor(x_val).permute(0, 2, 1)
    x_test_t = torch.tensor(x_test).permute(0, 2, 1)

    y_train_t = torch.tensor(y_train, dtype=torch.long)  # class numbers 0/1/2
    y_val_t   = torch.tensor(y_val, dtype=torch.long)
    y_test_t  = torch.tensor(y_test, dtype=torch.long)

    train_data  = TensorDataset(x_train_t, y_train_t)
    val_data    = TensorDataset(x_val_t, y_val_t)
    test_data   = TensorDataset(x_test_t, y_test_t)
    
    train_dataloader = DataLoader(dataset= train_data,
                                batch_size= BATCH_SIZE,
                                num_workers= N_WORKERS,
                                shuffle= True)
    
    val_dataloader = DataLoader(dataset= val_data,
                                batch_size= BATCH_SIZE,
                                num_workers= N_WORKERS,
                                shuffle= False)
    
    test_dataloader = DataLoader(dataset= test_data,
                                batch_size= BATCH_SIZE,
                                num_workers= N_WORKERS,
                                shuffle= False)
    
    return train_dataloader, val_dataloader, test_dataloader

def train_step(model: nn.Module,
                dataloader: torch.utils.data.DataLoader,
                loss_fn: nn.Module,
                optimizer: torch.optim.Optimizer,
                device: torch.device):
    
    model.to(device)
    model.train()
    train_loss, train_acc = 0, 0
    
    for X, y in DataLoader:
        X, y = X.to(device), y.to(device)
        
        y_logit = model(X)
        
        loss = loss_fn(y_logit, y)
        train_loss += loss.item()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        y_label = y_logit.argmax(dim=1)
        train_acc += (y_label == y).sum().item() / len(y_label)
        
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)

    return train_loss, train_acc

def val_test_step(model: nn.Module,
                dataloader: torch.utils.data.DataLoader,
                loss_fn: nn.Module,
                device: torch.device):
    
    model.to(device)
    model.eval()
    loss, acc = 0, 0
    
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            
            y_logit = model(X)
            
            loss = loss_fn(y_logit, y)
            loss += loss.item()
            
            y_label = y_logit.argmax(dim=1)
            acc += (y_label == y).sum().item() / len(y_label)
            
        loss = loss / len(dataloader)
        acc = acc / len(dataloader)
        
    return loss, acc

def train(model: nn.Module,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: torch.utils.data.DataLoader,
        test_dataloader: torch.utils.data.DataLoader,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        epochs: int,
        device: torch.device = device):
    
    model.to(device)
    
    result = {"train_loss": [],
                "train_acc": [],
                "val_loss": [],
                "val_acc": [],
                "test_loss": [],
                "test_acc": []}
    
    best_val_loss = float("inf")
    stop = 10
    stop_count = 0
    
    for epoch in tqdm(range(epochs)):
        
        train_loss, train_acc = train_step(model= model,
                                dataloader= train_dataloader,
                                loss_fn= loss_fn,
                                optimizer= optimizer,
                                device= device)
        
        val_loss, val_acc = val_test_step(model= model,
                                            dataloader= val_dataloader,
                                            loss_fn= loss_fn,
                                            optimizer= optimizer,
                                            device= device)
        
        result["train_loss"].append(train_loss)
        result["train_acc"].append(train_acc)
        result["val_loss"].append(val_loss)
        result["val_acc"].append(val_acc)

        print(f"Epoch: {epoch}: train_loss: {train_loss:4f}, train_acc: {train_acc:4f}, val_loss: {val_loss:4f}, val_acc{val_acc:4f}")
        
        if val_loss < best_val_loss:
            stop_count = 0
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_1128.pth")
            
            print("-----------")
            print(f"best_val_loss updated at Epoch: {epoch}")
            print("-----------")
            
        else:
            stop_count += 1
            if stop_count >= stop:
                print("-----------")
                print(f"No improvement, best_val_loss: {best_val_loss}")
                print("-----------")
                break
    
    test_loss, test_acc = val_test_step(model= model,
                                        dataloader= test_dataloader,
                                        loss_fn= loss_fn,
                                        device= device)
    
    result["test_loss"].append(test_loss)
    result["test_acc"].append(test_acc)
    
    print(f"test_loss: {test_loss:4f}, test_acc: {test_acc:4f}")

    return result


            
            
            

            
        
    
    
            
        
    

    
    

