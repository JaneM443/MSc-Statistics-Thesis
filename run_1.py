from src.utils import *
from tqdm.auto import tqdm
from src.smrot import *

## --------------------------- Define Parameters --------------------------- ##

K, n_seeds   = 1000, 100      ## number of projections, experimental iterations 
d_star       = 2                  ## Number of true informative dimensions (d*) 
d_sub        = 2                             ## Dimension of projected subspace
epsilon, sf  = 0.01, 1        ## entropic regularisation, datasize scale factor
n, m, k  = (np.array([500, 25, 40]) * sf).astype(int)   ## scaled data and k-nn

## ------------------------------------------------------------------------- ##

##! --------------------------- Setup experiment -------------------------- !##

data_params = {
    'n':         n, 
    'm':         m, 
    'generator': None,
    'seed':      None,
    'trivial':   False,
    'd_sub': d_sub,
    'd_star': d_star
}
init_params = {'epsilon': epsilon, 'k': k, 'K': K, 'agg': Aggregation(
    name = "custom", 
    lower_exclusion = 0, 
    upper_exclusion = 0
)}
label_schema = {
    "seed":      int,                                    ## Experimental loop
    "d":         int,                                    ## Ambient dimension
    "generator": str,                                       ## Data generator
    "k":         int,
    "K":         int,
    "epsilon":   float,
    "d_sub":     int, ## projection dimension,
    'd_star':    int, ## signal dimension
    "bag":       bool,
    "efforts":   bool,
    "sf":        int
}
exp_params  = {'results': [], 'fit_params': {}, 'label_params': {
    "seed":      None,                                    ## Experimental loop
    "d":         None,                                    ## Ambient dimension
    "generator": None,                                 
    "k":         k,
    "K":         K,
    "epsilon":   epsilon,
    "d_sub":     d_sub,
    'd_star':    d_star,
    "bag":       None,
    "efforts":   None,
    "sf":        sf
}}
if set(exp_params["label_params"]) != set(label_schema):
    raise ValueError("label_params does not match schema")
vars  = list(label_schema.keys())
types = list(label_schema.values())

##! ----------------------------------------------------------------------- !##

##* -------------------------- Configure Methods -------------------------- *##

## Initialise collector of all calculated scores across all projections
method_configs = [
    {
    'name'    : "MROT",
    'Class'   : MROT,
    'bag' : False,
    'efforts' : False, 
    'fit_params': {}
},
{
    'name'    : "SMROT",
    'Class'   : SMROT,
    'bag' : False,
    'efforts' : False,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : False,
        'use_effort' : False,
        },
},
{
    'name'    : "SMROT",
    'Class'   : SMROT,
    'bag' : True,
    'efforts' : False,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : True,
        'use_effort' : False,
        },
},
{
    'name'    : "SMROT",
    'Class'   : SMROT,
    'bag' : True,
    'efforts' : True,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : True,
        'use_effort' : True,
        },
},
{
    'name'    : "contrast",
    'Class'   : SMROT,
    'bag' : True,
    'efforts' : False,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : True,
        'use_effort' : False,
        },
},
{
    'name'    : "contrast",
    'Class'   : SMROT,
    'bag' : True,
    'efforts' : True,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : True,
        'use_effort' : True
        },
}
]

##* ----------------------------------------------------------------------- *##

## -------------------------- Set path information ------------------------- ##

dir, tag = "results", ""    
res_csv = os.path.join(dir, f"irrelevant_summary{tag}.csv")
err_csv = os.path.join(dir, f"irrelevant_failures{tag}.csv")

## -------------------------- Handle checkpointing ------------------------- ##

completed = load_completed(res_csv, vars = vars, types = types)
print(f"{len(completed)} results loaded, resuming experiment...")

##! -------------------------- Experimental loop -------------------------- !##
for data_generator in tqdm(
    [generate_independent_clusters], 
    desc = "Generator"
    ):

    ## Update parameters for current loop
    data_params['generator']                = data_generator
    exp_params['label_params']['generator'] = make_pretty(
        data_params['generator'].__name__
    )
    for d in tqdm(
        np.concatenate([
        np.arange(4,   10,   2),
        np.arange(10,  450,  50)
        ]),
        desc = "Dimension"
        ):
        for seed in tqdm(np.arange(n_seeds), desc = "Seed", leave = False):

            ## Update parameters for current loop
            data_params['d']                   = d
            data_params['seed']                = seed
            exp_params['label_params']['d']    = d
            exp_params['label_params']['seed'] = seed

            ## Generate the data and update parameters
            (init_params['mu'], 
                exp_params['X_test'], 
                exp_params['y_train'],  
                exp_params['y_test'] 
            ) = generate_data(data_params)

            ## Run each algorithm on training data and obtain results
            for method_config in method_configs:
                ## Unpack method configuration, to update loop_conf
                for key, value in method_config.items():
                    if key in ['name', 'Class']: 
                        init_params[key] = value
                    elif key in ["fit_params"]:
                        exp_params[key] = value
                    else:
                        ## Update sampling method parameters
                        exp_params['label_params'][key] = value

                ## Check config is unique
                loop_conf = list(exp_params['label_params'].values())
                if (*loop_conf, method_config['name']) in completed: continue
                if (*loop_conf, method_config['name'] + "_gmm_bic") in completed: 
                    continue
                
                try:
                    ## Initialise method and get experimental results
                    exp_params['method'] = initialise_method(init_params)
                    exp_params['method'] = fit_method(**(exp_params or {}))

                    if init_params['name'] == "SMROT":
                        for lower, upper, name                        in zip(
                            [0,  25,     90,      99.9,      0],  
                            [0,  25,     0,       0,         90],   
                            ["", "_iqr", "_mt90", "_mt99.9", "_min90"]
                            ):
                            ## Rename method
                            exp_params['method'].name = (
                                f"{init_params['name']}{name}"
                            )

                            ## Compute normalised trimmed scores
                            all_scores = exp_params['method'].all_scores
                            scores = get_trimmed_scores(all_scores, lower, upper)
                            if exp_params['label_params']["efforts"]:
                                scores = (
                                    exp_params['method']
                                    .compute_scores(scores)
                                ) 

                            ## Fit the regression model
                            exp_params['method'].fit_model(
                                new_scores = scores
                            )

                            new_results, _ = evaluate_method(
                                **(exp_params or {})
                            )
                            append_record(res_csv, new_results)

                    elif init_params['name'] == "contrast":
                        for weight_method in ["gmm", "dip"]:
                            ## Rename method
                            exp_params['method'].name = (
                                f"{init_params['name']}_{weight_method}"
                            )
                            
                            ## Compute contrast weighted scores
                            all_efforts = exp_params['method'].all_scores

                            if weight_method == "dip":
                                efforts = get_weighted_efforts(
                                    all_efforts,
                                    weight_method = weight_method
                                )

                                ## Fit the regression model
                                scores = (
                                    exp_params['method']
                                    .compute_scores(efforts)
                                )
                                exp_params['method'].fit_model(
                                    new_scores = scores
                                )

                                new_results, _ = evaluate_method(
                                    **(exp_params or {})
                                )
                                append_record(res_csv, new_results)
                            else:
                                efforts_list = get_weighted_efforts(
                                    all_efforts,
                                    weight_method = weight_method
                                )
                                for i, metric in enumerate(["bic", "aic"]):

                                    ## Fit the regression model 
                                    exp_params['method'].name = (
                                        f"{init_params['name']}"
                                        f"_{weight_method}_{metric}"
                                    )
                                    scores = (
                                        exp_params['method']
                                        .compute_scores(efforts_list[i])
                                    )
                                    exp_params['method'].fit_model(
                                        new_scores = scores
                                    )
                                        
                                    new_results, _ = evaluate_method(
                                        **(exp_params or {})
                                    )
                                    append_record(res_csv, new_results)

                    else:
                        new_results, _  = evaluate_method(**(exp_params or {}))
                        append_record(res_csv, new_results)

                except Exception as error:
                    log_failure(
                            err_csv, 
                            vars = vars, 
                            vals = loop_conf, 
                            method = init_params['name'], 
                            error = error
                    )        

##! ----------------------------------------------------------------------- !##
