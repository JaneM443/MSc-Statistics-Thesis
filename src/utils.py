###############################################################################
###                                 Imports                                 ###
###############################################################################

import inspect
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

from src.attributes import *
from src.experiment import Experiment
import os
import warnings
from collections import Counter

from sklearn.mixture import GaussianMixture
from diptest import diptest
import fastjet

###############################################################################
###                            Data Generation                              ###
###############################################################################

## --------------------- Independent cluster generator --------------------- ##

def generate_independent_clusters(
        seed:               int,
        n:                  int   = 500,
        m:                  int   = 25,
        d:                  int   = 2,
        d_star:             int   = 2,
        anomalous_mean:     float = -2.0,
        trivial:            bool  = False,
        anomalous_variance: float = 1.0,
        normal_variance:    float = 1.0,
        train_size:         float = 0.8,
        root:               str   = None,
    ) -> Tuple[Array, Array, Array, Array]:
    """
    Generates synthetic data where anomalies cluster separately from a normal 
    cluster in the first d_star (signal) dimensions, with d - d_star 
    irrelevant noise dimensions.

    Attributes:
    : seed                : random seed
    : n                   : number of normal samples
    : m                   : number of anomalous samples
    : d                   : ambient dimension
    : d_star               : number signal dimensions
    : anomalous_mean      : offset in each signal dimensions
    : trivial             : determines if running a trivial experiment
    : anomalous_variance  : variance of the anomalous cluster
    : normal_variance     : variance of the normal cluster
    : train_size          : fraction of samples used for training
    : root                : project root

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """
    if not trivial:
        ## Build perturbed mean: offset on the signal dims, zero elsewhere
        anomalous_mean_vector = np.append(
            [anomalous_mean] * d_star, [0.0] * (d - d_star)
        )
    else:
        ## Build trivially separated mean
        anomalous_mean_vector = [anomalous_mean] * d

    ## Set the dataset configuration
    data_spec = DataSpec(
        n                  = n,
        m                  = m,
        d                  = d,
        normal_variance    = normal_variance,
        anomalous_variance = anomalous_variance,
        anomalous_mean     = anomalous_mean_vector
    )

    ## Generate the data
    experiment = Experiment(
        root             = root,
        data_spec        = data_spec,
        generate_on_init = True,
        random_state     = seed
    )
    X = experiment.data.measure
    y = np.concatenate([np.repeat(0, n), np.repeat(1, m)])

    ## Return the test/train split
    ind_train, ind_test = train_test_split(
        np.arange(X.shape[0]),
        train_size   = train_size,
        stratify     = y,
        random_state = seed
    )
    return X[ind_train], X[ind_test], y[ind_train], y[ind_test]

## ----------------------- Add Irrelevant Dimensions ----------------------- ##

def embed_in_ambient_dim(
        seed: int,
        X:    Array,
        d:    int,
        sig:  float = 1.0
    ) -> Array:
    """
    Embeds a d-star dimensional anomaly signal into the first d-star azes of
    a d-dimensional ambient space, appending noise outside the subspace.

    Attributes:
    : seed                : random seed
    : X       : signal subspace, of shape (N, d_star)
    : d               : ambient dimension 
    : sig  : std of noise
    : seed            : random seed for the embedding basis and noise

    Returns:
    : X_embedded : data, of shape (N, d)
    """

    ## Verify parameters
    N, d_star = X.shape
    if d < d_star:
        raise ValueError(
            f"ambient dimension {d} cannot be smaller than signal "
            "dimension {d_star}"
        )

    ## Set seed
    rng = np.random.default_rng(seed)

    ## Embedd signal into d-dimensional space
    X_embedded = np.zeros((N, d))
    X_embedded[:, :d_star] = X

    ## Add noise to remaining dimensions
    if d > d_star:
        X_embedded[:, d_star:] = rng.normal(scale = sig, size=(N, d - d_star))
    return X_embedded

## ---------------------------- Moons generator ---------------------------- ##

def generate_moons(
        seed:       int,
        d:          int   = 2,
        d_star:     int   = 2,
        n:          int   = 500,
        m:          int   = 25,
        r:          float = 1.2,
        coverage:   float = 0.75,
        offset_x:   float = 0.0,
        sig:        float = 0.2,
        train_size: float = 0.8
    ) -> Tuple[Array, Array, Array, Array]:
    """
    Generates synthetic data where normal samples lie along an arc of a circle,
    and anomalous samples form a small offset Gaussian cluster.

    Attributes:
    : n          : number of normal samples
    : m          : number of anomalous samples
    : r          : radius of normal arc
    : coverage   : fraction of circle's circumference the arc covers
    : offset_x   : horizontal offset of anomalous cluster
    : sig        : standard deviation of noise
    : train_size : fraction of samples used for training
    : seed       : random seed

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """

    ## Verify coverage of normal cluster along the circumference
    assert 0 < coverage <= 1, "coverage must be a percentage in (0, 1]"
    ## Prevent future extension from causing error
    assert d_star == 2, "d_star is currently only supported for d_star = 2"
    

    ## Set numpy state to seed
    rng = np.random.default_rng(seed)

    ## Generate the data
    th = np.linspace(np.pi - np.pi * coverage, np.pi + np.pi * coverage, n)
    normal_x = r * np.cos(th) + rng.normal(size = n, scale = sig)
    normal_y = r * np.sin(th) + rng.normal(size = n, scale = sig)

    anomalous_x = rng.normal(scale = sig, size = m) + offset_x
    anomalous_y = rng.normal(scale = sig, size = m)

    X = np.vstack([
        np.column_stack([normal_x, normal_y]),
        np.column_stack([anomalous_x, anomalous_y])
    ])
    y = np.concatenate([np.repeat(0, n), np.repeat(1, m)])

    ## Accumulate irrelevant dimensions
    X = embed_in_ambient_dim(seed, X, d)

    ## Return the test/train split
    ind_train, ind_test = train_test_split(
        np.arange(X.shape[0]),
        train_size   = train_size,
        stratify     = y,
        random_state = seed
    )
    return X[ind_train], X[ind_test], y[ind_train], y[ind_test]

## ----------------------------- XOR generator ----------------------------- ##

def generate_xor(
        seed:       int,
        n:          int   = 500,
        m:          int   = 25,
        sig:        float = 0.35,
        train_size: float = 0.8
    ) -> Tuple[Array, Array, Array, Array]:
    """
    Generates synthetic data is a XOR pattern where normal and anomalous 
    samples are split across two diagonally-opposite quadrants. 

    Attributes:
    : n          : number of normal samples
    : m          : number of anomalous samples
    : sig        : standard deviation of noise
    : train_size : fraction of samples used for training
    : seed       : random seed

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """

    ## Set numpy state to seed
    rng = np.random.default_rng(seed)

    ## Latent variable determining the quadrant each point falls in
    z = rng.binomial(n = 1, p = 0.5, size = n + m)

    ## Generate the data
    n_first  = z[:n].sum()
    n_second = max(0, n - n_first)
    normal = np.vstack([
        rng.normal(loc = [-1,  1], scale = sig, size = (n_first,  2)),
        rng.normal(loc = [ 1, -1], scale = sig, size = (n_second, 2)),
    ])

    m_first  = z[n:].sum()
    m_second = max(0, m - m_first)
    anomalous = np.vstack([
        rng.normal(loc = [ 1,  1], scale = sig, size = (m_first,  2)),
        rng.normal(loc = [-1, -1], scale = sig, size = (m_second, 2)),
    ])

    X = np.vstack([normal, anomalous])
    y = np.concatenate([np.repeat(0, n), np.repeat(1, m)])

    ## Return the test/train split
    ind_train, ind_test = train_test_split(
        np.arange(X.shape[0]),
        train_size   = train_size,
        stratify     = y,
        random_state = seed
    )
    return X[ind_train], X[ind_test], y[ind_train], y[ind_test]

## --------------------------- Offline generator --------------------------- ##

def generate_offline_cluster(
    seed       : int,
    rho        : float = -0.9,
    n          : int   = 500, 
    m          : int   = 25,
    sig        : float = 0.35,
    train_size : float = 0.8
    ):
    """
    Generates synthetic data where anomalous samples have an inverse 
    correlation pattern to normal samples. 

    Attributes:
    : rho        : correlation strength
    : n          : number of normal samples
    : m          : number of anomalous samples
    : sig        : standard deviation of noise
    : train_size : fraction of samples used for training
    : seed       : random seed

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """

    ## Set numpy state to seed
    rng = np.random.default_rng(seed)

    cov = np.array([
        [1,   rho], 
        [rho, 1  ]
    ])
    normal_mean = [0, 0]
    normal = rng.multivariate_normal(
        normal_mean, 
        cov, 
        size = n
    )

    parallel_offset       = np.array([1, 1]) / np.sqrt(2)
    perpendicular_offset  = np.array([1, -1]) / np.sqrt(2)
    anomalous_mean        = parallel_offset + perpendicular_offset
    anomalous_variance    = np.array([
        [1,     sig], 
        [sig, 1    ]
    ])
    anomalous = rng.multivariate_normal(
        anomalous_mean, 
        anomalous_variance, 
        size = m
    )

    ## Combine synthetic data
    X = np.vstack([normal, anomalous])
    y = np.concatenate([np.repeat(0, n), np.repeat(1, m)])
    
    ## Create test and train split
    ind_train, ind_test = train_test_split(
        np.arange(X.shape[0]), 
        train_size   = train_size, 
        stratify     = y, 
        random_state = seed
    )

    ## Return X_train, X_test, y_train, y_test
    return X[ind_train], X[ind_test], y[ind_train], y[ind_test] 

## ------------------------ Generic dispatch wrapper ----------------------- ##

def generate_data(params: dict) -> Tuple[Array, Array, Array, Array]:
    """
    Calls a data generator using only the parameters present in it's signature.

    Attributes:
    : params : dictionary of parameters

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """
    generator = params['generator']
    accepted  = inspect.signature(generator).parameters
    filtered_params = {
        key: value for key, value in params.items() if key in accepted
    }
    return generator(**(filtered_params or {}))

###############################################################################
###                           LHCO Data Loader                              ###
###############################################################################

## ------------------------------ Definitions ------------------------------ ##    

COLUMNS = np.append([ 
        f"{name}{i//3 + 1}" for i in range(0, 2100, 3) 
        for name in ("pt","eta","phi")
    ], 
    ["labels"]
)
PADDING = 700
FEATURES        = [
    'mj1',
    'mj2',
    'mj3',
    'm_max',
    'm_min',
    'm_ratio',
    'm_diff',
    'm_tot',
    'mjj',
    'deltaR',
    'HT',
    'm_norm',
    'asymmetry',
    'jet1_width',
    'jet2_width',
    'jet1_area',
    'jet2_area',
    'label'
]
LHCO_FILENAME   =  "LHCOlympics/events_anomalydetection.h5"
jet_def         = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.8)

def name_features(df):
    """    
    Name and type the features of raw data for interpretable pre-processing.
    """
    df.columns    = COLUMNS                                  ## Rename features
    df["labels"]  = df["labels"].astype(int)          ## Cast labels to integer
    return df

## ---------------- Particle builder and feature engineering --------------- ##    

def split_particles(df, chunksize):
    """    
    Splits events into two-dimensional lists of particles.
    """
    ## Seperate labels and featres
    particles = df.iloc[:, :-1].to_numpy().reshape(chunksize, PADDING, 3)
    labels = df.iloc[:, -1].to_numpy()

    ## Mask padded particles
    mask = particles[:, :, 0] > 0
    particles = particles[mask]

    ## Obtain event and particle IDs for real particles
    event_ids = np.repeat(
        np.arange(chunksize), 
        mask.sum(axis = 1)
    )      
    particle_ids = np.concatenate([np.arange(PADDING)[m] for m in mask])

    ## Create dataframe containing all labelled particles 
    particle_df = pd.DataFrame({
        "event_id":    event_ids,
        "particle_id": particle_ids,
        "pT":          particles[:, 0],
        "eta":         particles[:, 1],
        "phi":         particles[:, 2]
    })
    particle_df["label"] = labels[particle_df["event_id"].values].astype(int)
    return particle_df

def build_particles(pt, eta, phi):
    """    
    Fast jet requires particle 4-momentum, for a massless particle: 
    
                            |p| = pT cosh eta
        (E, px, py, pz) = pT (|p|/p_T, cos(phi), sin(phi), sinh(eta))
        
    Returns the particles wrapped in the PseudoJet class.
    """
    particles = []
    mask = pt > 0
    for p, e, ph in zip(pt[mask], eta[mask], phi[mask]):
        px = p * np.cos(ph)
        py = p * np.sin(ph)
        pz = p * np.sinh(e)
        E = np.sqrt(px**2 + py**2 + pz**2)

        particles.append(fastjet.PseudoJet(
                px, py, pz, E
        ))
    return particles

def calculate_event_features(event, reduce = False):
    """
    Compute the high level physics informed features.
    """

    ## Reduced features based on correlation analysis
    reduced_features = [
        'mj1',
        'mj2',
        'm_max',
        'm_min',
        # 'm_diff',
        # 'm_tot',
        'mjj',
        'HT',
        # 'm_norm',
        'asymmetry',
        'label'
    ]

    ## Build jet representation of the event
    particles = build_particles(
        event["pT"], 
        event["eta"], 
        event["phi"]
    )
    cluster = fastjet.ClusterSequence(particles, jet_def)
    jets = sorted(
        cluster.inclusive_jets(), 
        key = lambda jet: jet.pt(),  #! jet.m()
        reverse = True
    )    
    if len(jets) < 2:
        if reduce:
            return pd.Series({
                feature: 0 for feature in reduced_features
                })
        else:
            return pd.Series({
                feature: 0 for feature in FEATURES
                })

    ## Compute physics informed features 
    HT = sum(jet.pt() for jet in jets)
    j1 = jets[0]
    j2 = jets[1]
    mj1 = j1.m()
    mj2 = j2.m()
    mj3 = jets[2].m() if len(jets) > 2 else 0
    m_max = max(mj1, mj2)
    m_min = min(mj1, mj2)
    m_diff = m_max - m_min
    m_tot = m_max + m_min
    jet1_width = j1.pt() / (j1.e() + 1e-8)
    jet2_width = j2.pt() / (j2.e() + 1e-8)

    full = {
        'mj1'       : mj1,                               ## Mass of leading jet
        'mj2'       : mj2,                                ## Mass of second jet
        'mj3'       : mj3,
        'm_max'     : m_max,
        'm_min'     : m_min,
        'm_ratio'   : m_min/m_max if m_max > 0 else 0,
        'm_diff'    : m_max - m_min,
        'm_tot'     : m_tot,
        'mjj'       : (j1 + j2).m(),                          ## Invariant mass
        'deltaR'    : j1.delta_R(j2),                  ## Distance between jets
        'HT'        : HT,                                     ## Total activity
        'm_norm'    : m_max/HT if HT > 0 else 0, 
        'asymmetry' : m_diff / m_tot if m_tot > 0 else 0, 
        'jet1_width': jet1_width,
        'jet2_width': jet2_width,
        'label': event['label'].iloc[0]
    }
    return pd.Series(full if not reduce else {
        feature: full[feature] for feature in reduced_features
    })

def load_lhc(
        seed:                int,
        train_size:          float = 0.8,
        lhco_type:           str   = "raw",
        chunksize:           int   = 525,
    ) -> Tuple[Array, Array, Array, Array]:
    """
    Loads a chunk of the LHCO R&D data.

    Attributes:
    : seed                : random seed
    : train_size          : fraction of samples used for training
    : lhco_type           : pre-processing
    : chunksize           : subsample size

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """

    ## Load the next chunk 
    chunk = pd.read_hdf(
        LHCO_FILENAME, 
        start = seed * chunksize, 
        stop = (seed + 1) * chunksize
    )
    if lhco_type == "reduced_features":
        chunk = split_particles(chunk, chunksize).groupby("event_id").apply(
            lambda event: calculate_event_features(event, reduce = True)
        )
    elif lhco_type == "all_features":
        chunk = split_particles(chunk, chunksize).groupby("event_id").apply(
            lambda event: calculate_event_features(event, reduce = False)
        )
    elif lhco_type == "truncated":
        chunk = chunk.loc[:, (chunk != 0).any(axis = 0)]
        
    X = chunk.iloc[:, : -1].to_numpy()
    y = chunk.iloc[:, -1].to_numpy()

    ## Return the test/train split
    ind_train, ind_test = train_test_split(
        np.arange(X.shape[0]),
        train_size   = train_size,
        stratify     = y,
        random_state = seed
    )
    return X[ind_train], X[ind_test], y[ind_train], y[ind_test]

###############################################################################
###                           ADBench Data Loader                           ###
###############################################################################

def load_adbench(
        seed:                int,
        X:                   Array,
        y:                   Array,
        limit:               int = 2000,
        train_size:          float = 0.8
    ) -> Tuple[Array, Array, Array, Array]:
    """
    Loads a chunk of the LHCO R&D data.

    Attributes:
    : seed                : random seed
    : X                   : data
    : y                   : labels
    : limit               : truncate datasets to this size
    : train_size          : fraction of samples used for training

    Returns:
    : X_train, X_test, y_train, y_test : for fitting and evaluation
    """

    ## Separate into test/train split 
    ind_train, ind_test = train_test_split(
        np.arange(X.shape[0]), 
        train_size   = train_size,
        stratify     = y,
        random_state = seed
    )

    ## Truncate train data if too large
    if len(ind_train) > limit:
        ind_train, _ = train_test_split(
            ind_train, 
            train_size = limit, 
            stratify   = y[ind_train]
        )
    return X[ind_train], X[ind_test], y[ind_train], y[ind_test]
        
###############################################################################
###                             Method Fitting                              ###
###############################################################################

## --------------------------- Method initialiser -------------------------- ##

def initialise_method(init_params: dict):
    """
    Initialises a method using only the parameters present in it's signature.

    Attributes:
    : init_params : dictionary containing method and constructor kwargs

    Returns:
    : instance of initialised method
    """
    Class = init_params['Class']
    accepted = inspect.signature(Class.__init__).parameters
    filtered_params = {
        key: value for key, value in init_params.items() if key in accepted
    }
    return Class(**(filtered_params or {}))

## ---------------------------- Fit and evaluate --------------------------- ##

def get_trimmed_scores(
        all_scores: Array, 
        lower_exclusion: float = 25.0,
        upper_exclusion: float = 25.0
    ):

    ## Compute quantile ranges
    lower_quantiles, upper_quantiles = np.percentile(
        all_scores,
        [lower_exclusion, 100 - upper_exclusion], 
        axis = -1,
        keepdims = True
    )
    ## Exclude outlying score
    mask = (lower_quantiles <= all_scores) & (all_scores <= upper_quantiles)

    ## Verify if sufficient projections
    projections = mask.sum(axis = -1)
    if np.any(projections < 1):
        raise ValueError("Exclusion percentage leaves no values to average")

    ## Return average of trimmed scores
    return (all_scores * mask).sum(axis = -1) / projections

def get_weighted_efforts(
        all_efforts: Array,
        weight_method: str = "gmm"
    ):
    """
    Accepts collection of raw transportation efforts, computes weights and
    aggregates the efforts.

    Attributes:
    : all_efforts : collections raw transportation efforts, of shape (N, K)
    : weights : collections raw transportation efforts, of shape (K, )

    Returns:
    : efforts : aggregated efforts, of shape (N, )
    """
    _, K = all_efforts.shape
    weights = np.zeros(K)
    weights2 = np.zeros(K) 
    if weight_method == "gmm":

        ## Initialise fitter of gaussian mixture likelihood
        g1 = GaussianMixture(n_components = 1) 
        g2 = GaussianMixture(n_components = 2)

        ## Compute BIC metric
        for l in range(K):
            x = all_efforts[:, l].reshape(-1, 1)
            g1.fit(x)
            g2.fit(x)
            weights[l] = max(g1.bic(x) - g2.bic(x), 0)
            weights2[l] = max(g1.aic(x) - g2.aic(x), 0)

        ## Verify if sufficient projections
        norm = weights.sum()
        norm2 = weights2.sum()
        if norm == 0:
            weights = np.ones(K)
            norm = 1 
            ## raise ValueError("GMM BIC Weighting leaves nothing to average")
        if norm2 == 0:
            weights2 = np.ones(K)
            norm2 = 1 #
            ## raise ValueError("GMM AIC Weighting leaves nothing to average")

        ## Return weighted average of efforts (bic, aic)
        return (all_efforts @ weights) / norm, (all_efforts @ weights2) / norm   

    elif weight_method == "dip":

        ## Compute dip metric
        for l in range(K):
            x = all_efforts[:, l]
            _, p = diptest(x)
            weights[l] = max(1 - p, 0)

        ## Verify if sufficient projections
        norm = weights.sum()
        if norm == 0:
            raise ValueError("DIP Weighting leaves nothing to average")
        
        ## Return weighted average of efforts
        return (all_efforts @ weights) / norm
    
    else:
        raise ValueError("This weighting method is not supported")

def warning_wrapper(fit_fn, fit_params: Optional[dict] = None):
    """
    Catch convergence warnings.
    """
    with warnings.catch_warnings(record = True) as caught:

        ## Catch every warning
        warnings.simplefilter("always")
        result = fit_fn(**(fit_params or {}))
        message_counts = Counter(str(w.message) for w in caught)

    return result, message_counts

def fit_method(
        method,
        results:      Optional[list]  = None,
        efforts:      bool            = False,
        fit_params:   dict            = None,
        X_test:       Optional[Array] = None,
        y_test:       Optional[Array] = None,
        y_train:      Optional[Array] = None,
        label_params: dict            = None
    ) -> object:
    """
    Fits and returns a method under given configuration.

    Attributes:
    : method       : MROT/SMROT instance
    : fit_params   : parameters for fitting

    Returns:
    : method  : fitted method instance
    """

    ## Log warnings
    with open("warnings.log", "a") as f:
        ## Fit the method, this was for comparing the shape of distributions
        # if fit_params["use_efforts"]:
            
        #     (method.C, 
        #     method.gamma, 
        #     method.scores, 
        #     method.efforts
        #     ), warning_messages = warning_wrapper(
        #         method.run_mrot, fit_params
        #     )
        #     method.fit_model()
        # else:
        _, warning_messages = warning_wrapper(
            method.fit, fit_params
        )
        f.write(f"{method.name},{fit_params},{warning_messages}\n")

    return method

def evaluate_method(
        method,
        results:      list,
        X_test:       Array,
        y_test:       Array,
        y_train:      Array,
        efforts:      bool = False,
        label_params: dict = None,
        fit_params:   dict = None,
        verbose:      bool = False
    ) -> Tuple[list, object]:
    """
    Evaluates a fitted method, returning appended results.

    Attributes:
    : method       : MROT/SMROT instance
    : results      : current collection of results
    : X_test       : test measure,   of shape (N_test, d)
    : y_test       : test labels,    of shape (N_test, )
    : y_train      : train labels,   of shape (N_train, )
    : efforts      : determines if fitting manually to obtain efforts
    : label_params : extra fields to add to results

    Returns:
    : results : mutated results list
    : method  : fitted method instance
    """

    ## Evaluate the method
    y_pred  = method.predict(X_test)
    if verbose:
        results.extend([
            {
                'method':  method.name,
                'score':   method.scores[i],
                'efforts': method.efforts[i] if efforts else None,
                'roc-auc': roc_auc_score(          y_test, y_pred),
                'pr-auc':  average_precision_score(y_test, y_pred),
                'label':   label,
                **(label_params or {}),
            }
            for i, label in enumerate(y_train)
        ])
    else:
        results = [
            {
                'method':  method.name,
                'roc-auc': roc_auc_score(          y_test, y_pred),
                'pr-auc':  average_precision_score(y_test, y_pred),
                **(label_params or {}),
            }
        ]

    ## Return results
    return results, method

###############################################################################
###                            Checkpoint helpers                           ###
###############################################################################

## ------------------------- Load previous results ------------------------- ##

def load_completed(path, vars = ["d"], types = [int]):
    """
    Loads the configuration of all previous results such that they will not be
    re-computed.

    Attributes:
    : path  : location of result checkpoint file
    : vars  : variables determining one unqiue configuration
    : types : types for values in each variable
    """

    ## Checks prior experiments have been run
    if not os.path.exists(path): return set()
    
    ## Reads the unique logged configurations, casting types correctly
    existing = pd.read_csv(path)
    return set(zip(
            *[existing[var].astype(type) for var, type in zip(vars, types)],
            existing["method"]
    ))

## ------------------------------ Save results ----------------------------- ##

def append_record(path, results):
    """
    Saves a given set of results to the result checkpoint file. Note, we don't
    enforce the header to match existing file.

    Attributes:
    : path    : location of results file
    : results : set of lines to append
    """
    
    ## Write given results to the checkpoint file
    pd.DataFrame(results).to_csv(
        path,
        mode   = "a",
        header = not os.path.exists(path),
        index  = False
    )

## ----------------------------- Report failure ---------------------------- ##

def log_failure(path, vars, vals, method, error):
    """
    Reports a failure for the experiment configuration in var.

    Attributes:
    : path  : location of results file
    : vars  : variables determining one unqiue configuration
    : vals  : specific values of this configuration
    : error : the failure
    """

    ## Write one line to the failure log describing the error
    pd.DataFrame([{
            **{var : val for var, val in zip(vars, vals)},
            "method" : method,
            "error"  : str(error)
        }]).to_csv(
        path,
        mode   = "a",
        header = not os.path.exists(path),
        index  = False
    )
