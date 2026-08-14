from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from avalanche.benchmarks.classic import SplitMNIST, SplitFMNIST, SplitCIFAR10, SplitCIFAR100
from avalanche.training.supervised import Naive, EWC, LwF, Replay, DER


# Split-task benchmarks: divide classes em experiências sequenciais
BENCHMARK_REGISTRY = {
    'mnist': lambda seed: SplitMNIST(n_experiences=5, seed=seed),
    'fmnist': lambda seed: SplitFMNIST(n_experiences=5, seed=seed),
    'cifar10': lambda seed: SplitCIFAR10(n_experiences=5, seed=seed),
    'cifar100': lambda seed: SplitCIFAR100(n_experiences=10, seed=seed),
}


def get_benchmark(dataset, seed):
    return BENCHMARK_REGISTRY[dataset](seed)


def get_strategy(strategy_name, model, eval_plugin, params):
    # Monta args comuns e despacha a estratégia com seus params específicos
    optimizer = SGD(model.parameters(), lr=params['lr'], momentum=0.9)
    criterion = CrossEntropyLoss()

    base = dict(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_mb_size=params.get('batch_size', 32),
        train_epochs=params.get('epochs', 10),
        eval_mb_size=100,
        device=params.get('device', 'cpu'),
        evaluator=eval_plugin,
    )

    builders = {
        'naive': lambda: Naive(**base),
        'ewc': lambda: EWC(**base, ewc_lambda=params['ewc_lambda']),
        'lwf': lambda: LwF(**base, alpha=params['alpha'], temperature=params['temperature']),
        'replay': lambda: Replay(**base, mem_size=params['mem_size']),
        'der': lambda: DER(**base, mem_size=params['mem_size'], alpha=params['alpha'], beta=params['beta']),
    }

    return builders[strategy_name]()