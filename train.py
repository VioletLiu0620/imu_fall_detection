import numpy as np
import torch
from tqdm import tqdm
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, classification_report
from load_data import load_data

CLASSES = ["Non-fall", "Pre-fall", "Fall"]

def get_dataloaders(BATCH_SIZE=32, N_WORKERS=0):
    # N_WORKERS=0: data is already in memory, and >0 on macOS needs extra setup
    x_train, x_val, x_test, y_train, y_val, y_test = load_data()
    
    y_train = y_train.argmax(axis=1)
    y_val   = y_val.argmax(axis=1)
    y_test  = y_test.argmax(axis=1)

    # no info on gly, so accel magnitude only: (N, 256, 6) → (N, 256, 1)
    x_train = np.linalg.norm(x_train[:, :, :3], axis=2, keepdims=True)
    x_val   = np.linalg.norm(x_val[:, :, :3],   axis=2, keepdims=True)
    x_test  = np.linalg.norm(x_test[:, :, :3],  axis=2, keepdims=True)
    
    print(f"Median of x_train: {np.median(x_train)}\n")
    
    x_train_t = torch.tensor(x_train).permute(0, 2, 1)   # → (N, 1, 256)
    x_val_t   = torch.tensor(x_val).permute(0, 2, 1)
    x_test_t  = torch.tensor(x_test).permute(0, 2, 1)
    
    y_train_t = torch.tensor(y_train, dtype=torch.long) 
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
    train_loss = 0
    all_preds, all_labels = [], []
    
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        
        y_logit = model(X)
        
        loss = loss_fn(y_logit, y)
        train_loss += loss.item()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        y_label = y_logit.argmax(dim=1)
        all_preds.append(y_label.detach().cpu())
        all_labels.append(y.cpu())
        
    train_loss = train_loss / len(dataloader)
    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    train_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return train_loss, train_f1

def val_test_step(model: nn.Module,
                dataloader: torch.utils.data.DataLoader,
                loss_fn: nn.Module,
                device: torch.device):
    
    model.to(device)
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            
            y_logit = model(X)
            
            loss = loss_fn(y_logit, y)    
            total_loss += loss.item()  
            
            y_label = y_logit.argmax(dim=1)
            all_preds.append(y_label.cpu())
            all_labels.append(y.cpu())
            
    total_loss = total_loss / len(dataloader)
    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        
    return total_loss, f1, all_preds, all_labels

def train(model: nn.Module,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: torch.utils.data.DataLoader,
        test_dataloader: torch.utils.data.DataLoader,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        epochs: int,
        device: torch.device):
    
    model.to(device)
    
    result = {"train_loss": [],
                "train_f1": [],
                "val_loss": [],
                "val_f1": [],
                "test_loss": [],
                "test_f1": []}
    
    best_val_loss = float("inf")
    stop = 10
    stop_count = 0
    
    for epoch in tqdm(range(epochs)):
        
        train_loss, train_f1 = train_step(model= model,
                                dataloader= train_dataloader,
                                loss_fn= loss_fn,
                                optimizer= optimizer,
                                device= device)
        
        val_loss, val_f1, _, _ = val_test_step(model= model,
                                            dataloader= val_dataloader,
                                            loss_fn= loss_fn,
                                            device= device)
        
        result["train_loss"].append(train_loss)
        result["train_f1"].append(train_f1)
        result["val_loss"].append(val_loss)
        result["val_f1"].append(val_f1)
        
        print("\n")      
        print(f"Epoch: {epoch}: train_loss: {train_loss:.4f}, train_f1: {train_f1:.4f}, val_loss: {val_loss:.4f}, val_f1: {val_f1:.4f}")
        
        if val_loss < best_val_loss:
            stop_count = 0
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_mag.pth")
            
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
    
    model.load_state_dict(torch.load("best_mag.pth", map_location=device))
    
    test_loss, test_f1, test_preds, test_labels = val_test_step(model= model,
                                        dataloader= test_dataloader,
                                        loss_fn= loss_fn,
                                        device= device)
    
    result["test_loss"].append(test_loss)
    result["test_f1"].append(test_f1)
    
    print(f"test_loss: {test_loss:.4f}, test_macro_f1: {test_f1:.4f}")
    print(classification_report(test_labels, test_preds, target_names=CLASSES, digits=4, zero_division=0))

    return result


            
            
            

            
        
    
    
            
        
    

    
    

