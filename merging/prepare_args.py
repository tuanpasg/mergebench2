import argparse

def create_parser():
    _parser = argparse.ArgumentParser(description='Configuration for MergeBench')

    # DDP
    _parser.add_argument("--local_rank", type=int, default=0)

    # Task arithmetic
    _parser.add_argument('--scaling-coef', default=1, type=float)

    # TIES
    _parser.add_argument('--K', default=0.2, type=float)
    _parser.add_argument('--merge_func', default="sum", type=str)

    # DARE
    _parser.add_argument('--p', default=0.8, type=float)

    # LocalizeAndStitch
    _parser.add_argument('--sigmoid_bias', default=3, type=float)
    _parser.add_argument('--sparsity', default=0.1, type=float)
    _parser.add_argument('--lr', default=1e8, type=float)
    _parser.add_argument('--n_epochs', default=1, type=int)
    _parser.add_argument('--l1_strength', default=0.0, type=float)
    _parser.add_argument('--dataless', action='store_true')

    # Consensus
    _parser.add_argument('--k', default=2, type=int)
    _parser.add_argument('--lamda', default=[0.5], type=float, nargs='+',
                         help='Lambda(s) for consensus masks; one per task or a single value to broadcast')
    _parser.add_argument('--lamda_tuning', action='store_true',
                         help='Only run tune_lamda_all and skip merge')

    # RegMean
    _parser.add_argument('--task_names', type=str)
    _parser.add_argument('--reduction', type=float)

    # Fisher
    _parser.add_argument("--fisher_only", action="store_true", help='fisher-stage1')
    _parser.add_argument("--merge_only", action="store_true", help='fisher-stage2')
    _parser.add_argument("--save_group", type=str, default=None)
    _parser.add_argument("--model_coeff_value", type=float, default=0.3)
    _parser.add_argument("--keep_checkpoints", action="store_true", help='whether delete intermediate files')
    
    # LineS
    _parser.add_argument('--beta-coef', default=1, type=float)

    # CABS
    _parser.add_argument('--n', default=64, type=int, help='CABS n:m pruning keep count')
    _parser.add_argument('--m', default=256, type=int, help='CABS n:m pruning block size')
    _parser.add_argument('--pruned_subdir', default='pruned_models', type=str, help='CABS pruned model output subdir')
    _parser.add_argument('--no-save-pruned-models', dest='save_pruned_models', action='store_false',
                         help='Disable saving per-task pruned models')
    _parser.add_argument('--no-warn-min-overlap-fallback', dest='warn_min_overlap_fallback', action='store_false',
                         help='Disable CABS min-overlap fallback warnings')
    _parser.set_defaults(save_pruned_models=True, warn_min_overlap_fallback=True)

    # ISO
    _parser.add_argument('--common-space-fraction', default=0.8, type=float, help='IsoCTS common subspace fraction')
    _parser.add_argument('--validate-gen-flag', action='store_true',
                         help='IsoCTS: generate multiple merged models from one merged task vector')
    _parser.add_argument('--validate-scaling-start', default=0.0, type=float,
                         help='IsoCTS validate generation scaling start (inclusive)')
    _parser.add_argument('--validate-scaling-stop', default=1.0, type=float,
                         help='IsoCTS validate generation scaling stop (exclusive)')
    _parser.add_argument('--validate-scaling-step', default=0.2, type=float,
                         help='IsoCTS validate generation scaling step')
    return _parser

def prepare_args(params):
    kwargs = {}
    if params.algo == 'TaskArithmetic':
        kwargs['scaling_coef'] = params.scaling_coef
    elif params.algo == 'TIES':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['merge_func'] = params.merge_func
        kwargs['K'] = params.K
    elif params.algo == 'DARE':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['p'] = params.p
    elif params.algo == 'LocalizeAndStitch':
        kwargs['sparsity'] = params.sparsity
        kwargs['dataless'] = params.dataless
        kwargs['sigmoid_bias'] = params.sigmoid_bias
        if not params.dataless:
            kwargs['learning_rate'] = params.lr
            kwargs['num_train_epochs'] = params.n_epochs
            kwargs['l1_strength'] = params.l1_strength
    elif params.algo == 'Consensus':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['k'] = params.k
        kwargs['lamda'] = params.lamda
        kwargs['lamda_tuning'] = params.lamda_tuning
    elif params.algo == 'RegMean':
        kwargs['task_names'] = params.task_names
        kwargs['reduction'] = params.reduction
    elif params.algo == 'Fisher':
        kwargs['task_names'] = params.task_names
        kwargs['merge_only'] = params.merge_only
        kwargs['fisher_only'] = params.fisher_only
        kwargs['save_group'] = params.save_group
        kwargs['model_coeff_value'] = params.model_coeff_value
        kwargs['keep_checkpoints'] = params.keep_checkpoints
    elif params.algo == 'LiNeS':
        kwargs['beta_coef'] = params.beta_coef
    elif params.algo == 'CABS':
        kwargs['n'] = params.n
        kwargs['m'] = params.m
        kwargs['scaling_coef'] = params.scaling_coef
        # kwargs['save_pruned_models'] = params.save_pruned_models
        # kwargs['pruned_subdir'] = params.pruned_subdir
        # kwargs['warn_min_overlap_fallback'] = params.warn_min_overlap_fallback
    elif params.algo == 'IsoCTS':
        kwargs['scaling_coef'] = params.scaling_coef
        kwargs['common_space_fraction'] = params.common_space_fraction
        kwargs['validate_gen_flag'] = params.validate_gen_flag
        kwargs['validate_scaling_start'] = params.validate_scaling_start
        kwargs['validate_scaling_stop'] = params.validate_scaling_stop
        kwargs['validate_scaling_step'] = params.validate_scaling_step
    else:
        raise ValueError('No support merging method {}'.format(params.algo)) 

    return kwargs
