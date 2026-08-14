# Experimento ativo
DATASET = 'cifar10' # opções: 'mnist', 'fmnist', 'cifar10', 'cifar100'
STRATEGY = 'der'  # opções: 'naive', 'ewc', 'lwf', 'der', 'replay'. 

# Protocolo de reprodutibilidade
SEEDS = [0, 42, 1337, 2024, 999]

# Hiperparâmetros gerais de treino (utilizar best_params para cada estratégia/dataset)
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001

# Hiperparâmetros específicos por estratégia (utilizar best_params para cada estratégia/dataset)
EWC_LAMBDA = 1000.0
LWF_ALPHA = 1.0
LWF_TEMP = 1.0
DER_ALPHA = 0.5
DER_BETA = 0.5

# Tamanho do buffer de memória por dataset 
BUFFER_SIZES = {'mnist': 500, 'fmnist': 500, 'cifar10': 500, 'cifar100': 500}

# Hardware
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 2