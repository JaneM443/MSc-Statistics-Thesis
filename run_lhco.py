from src.utils import *
from tqdm.auto import tqdm
from src.smrot import *

## -------------------------- Set path information ------------------------- ##

dir, tag = "results", ""   
res_csv = os.path.join(dir, f"lhco_summary{tag}.csv")
err_csv = os.path.join(dir, f"lhco_failures{tag}.csv")


## --------------------------- Define Parameters --------------------------- ##

epsilon = 0.04 
k       = 60 
K       = 1000
n_seeds = 50
sf      = 10
d_sub   = 1 

## ------------------------------------------------------------------------- ##

##! --------------------------- Setup experiment -------------------------- !##


data_params = {
    'generator': load_lhc, 
    'seed': None, 
    'chunksize': 525 * sf
    #! nothing else, not generating anything
}
init_params = {'epsilon': epsilon, 'k': k, 'K': K, 'agg': Aggregation(
    name = "custom", 
    lower_exclusion = 0, 
    upper_exclusion = 0
)}
label_schema = {
    "seed":      int,                                  
    "k":         int,
    "K":         int,
    "generator": str,
    "lhco_type": str,
    "epsilon":   float,
    "bag":       bool,
    "efforts":   bool,
    "sf":        int,
    "d_sub":     int
}
exp_params  = {'results': [], 'fit_params': {}, 'label_params': {
    "seed":      None,                                                    
    "k":         k,
    "K":         K,
    'generator': make_pretty(data_params['generator'].__name__),
    'lhco_type': None,
    "epsilon":   epsilon,
    "bag":       None,
    "efforts":   None,
    "sf":        sf,
    "d_sub":     d_sub
}}
if set(exp_params["label_params"]) != set(label_schema):
    raise ValueError("label_params does not match schema")
vars  = list(label_schema.keys())
types = list(label_schema.values())

##! ----------------------------------------------------------------------- !##

##* -------------------------- Configure Methods -------------------------- *##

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
    'bag' : False,
    'efforts' : True,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : False,
        'use_effort' : True,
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
}, 
{
    'name'    : "contrast",
    'Class'   : SMROT,
    'bag' : False,
    'efforts' : True,
    'fit_params': {
        'fit_regression' : False, 
        'manually_agg': True,
        'd_sub' : d_sub,
        'bag' : False,
        'use_effort' : True,
        },
},
{
    'name'    : "contrast",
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
}
]

##* ----------------------------------------------------------------------- *##

## -------------------------- Handle checkpointing ------------------------- ##

completed = load_completed(res_csv, vars = vars, types = types)
print(f"{len(completed)} results loaded, resuming experiment...")

##! -------------------------- Experimental loop -------------------------- !##

for lhco_type in tqdm([
    "raw", 
    "reduced_features", 
    "all_features", 
    "truncated"
    ], 
    desc = "Processing"
    ):
    for seed in tqdm(np.arange(n_seeds), desc = "Seed", leave = False):

        ## Update parameters for current loop
        data_params['lhco_type']                = lhco_type
        data_params['seed']                     = seed
        exp_params['label_params']['lhco_type'] = lhco_type
        exp_params['label_params']['seed']      = seed
        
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
                    for lower,          upper,        name        in zip(
                        [0, 25, 99.9],  [0, 25, 0],   ["", "_iqr", "_mt"]
                        ):
                        ## Rename method
                        exp_params['method'].name = (
                            f"{init_params['name']}{name}"
                        )

                        ## Compute normalised trimmed scores
                        all_scores = exp_params['method'].all_scores
                        scores = get_trimmed_scores(all_scores, lower, upper)
                        if exp_params['label_params']["efforts"]:
                            scores  = (
                                exp_params['method'].compute_scores(scores)
                            )

                        ## Fit the regression model on the current aggregation
                        exp_params['method'].fit_model(new_scores = scores)
                        
                        new_results, _ = evaluate_method(**(exp_params or {}))
                        append_record(res_csv, new_results)

                elif init_params['name'] == "contrast":
                    for weight_method in ["gmm", "dip"]: 
                        ## Rename method
                        exp_params['method'].name = (
                            f"{init_params['name']}_{weight_method}"
                        )
                        
                        ## Compute contrast weighted scores
                        all_efforts = exp_params['method'].all_scores ## Note, efforts

                        if weight_method == "dip":
                            efforts = get_weighted_efforts(
                                all_efforts,
                                weight_method = weight_method
                            )

                            ## Fit the regression model on the current aggregation
                            scores  = (
                                exp_params['method']
                                .compute_scores(efforts)
                            )
                            exp_params['method'].fit_model(new_scores = scores)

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
                                ## Fit the regression model on the current aggregation
                                exp_params['method'].name = (
                                    f"{init_params['name']}"
                                    f"_{weight_method}_{metric}"
                                    )
                                scores  = (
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
                    new_results, _ = evaluate_method(**(exp_params or {}))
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