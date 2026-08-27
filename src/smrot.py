###############################################################################
###                                 Imports                                 ###
###############################################################################

from src.attributes import *
import ot
import os
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde
from sklearn.neighbors import NearestNeighbors, KernelDensity
from sklearn.mixture import GaussianMixture
from joblib import Parallel, delayed
from tqdm.auto import tqdm

###############################################################################
###                             Original Method                             ###
###############################################################################


## --------- Mass Repulsive Optimal Transport (MROT) Implementation -------- ##

class MROT():
    """ 
    Implements the MROT algorithm via the following four steps,

    Step 1. Compute the optimal plan under the engineered cost
    Step 2. Compute the transportation efforts for each observation
    Step 3. Compute anomaly scores by normalising the transportation efforts
    Step 4. Fit a regression model which maps observations to an anomaly score

    Arguments:
    : mu                : empirical measure,      of shape (N, d) 
    : epsilon           : entropic regularisation penalty
    : k                 : no. of nearest neighbours that define exclusion zone
    : density_estimator : density estimation method
    : regressor         : model which maps observations to anomaly scores
    : max_iterations    : maximum number of iterations used to compute OT plan
    : name              : optional naming of instance

    : N                 : number of observations
    : d                 : dimension of observations
    : h                 : bandwidth selection method for density estimation
    : bins              : number of bins for density estimation 

    Placeholder attributes:
    : C                 : cost matrix,            of shape (N, N)
    : gamma             : optimal transport plan, of shape (N, N)
    : scores            : anomaly scores,         of shape (N, )
    : efforts           : transportation efforts, of shape (N, )
    : psi               : mapping from observations to anomaly score 
    """

    ## ------------------- Initialises the MROT solution ------------------- ##
    def __init__(self, 
                 mu:                Array,
                 epsilon:           float      = 0.01, 
                 k:                 int        = 40,  
                 density_estimator: DEMethod   = "scipy_kde", 
                 regressor:         Regressor  = XGBoost,
                 max_iterations:    int        = 5000,
                 name:              str | None = None 
                 ) -> None:
        
        ## ------------------------- Set attributes ------------------------ ##
        self.mu                = self._validate_mu(mu)        
        self.epsilon           = self._validate_epsilon(epsilon) 
        self.k                 = self._validate_k(k)
        self.density_estimator = self._validate_de(density_estimator)
        self.regressor         = self._validate_regressor(regressor)
        self.max_iterations    = self._validate_max_iter(max_iterations)
                                   
        self.N, self.d         = self.mu.shape
        self.name              = str(name)     
        self.h                 :str = "scott"  
        self.bins              :int = int(1e3)
        ## ----------------------------------------------------------------- ##

        ## ---------------------- Create placeholders ---------------------- ##
        self.C:       PlaceholderArray = None
        self.gamma:   PlaceholderArray = None
        self.scores:  PlaceholderArray = None
        self.efforts: PlaceholderArray = None
        self.psi:     Regressor        = None
        ## ----------------------------------------------------------------- ##
    ## --------------------------------------------------------------------- ##

    ## ------------------------- Validation helpers ------------------------ ##
    @classmethod
    def _validate_mu(cls, mu: Array) -> Array:
        if not isinstance(mu, np.ndarray):
            raise TypeError("mu must be a NumPy array)")
        if mu.ndim != 2:
            raise ValueError("mu must have shape (N, d)")
        return mu.astype(np.float64, copy = False) ## Cast measure to float
    
    @classmethod 
    def _validate_epsilon(cls, epsilon: float) -> float:
        if not isinstance(epsilon, (int, np.integer, float, np.floating)):
            raise TypeError("epsilon must be numeric")
        if epsilon < 0.0:
            raise ValueError("epsilon must be non-negative") 
        return float(epsilon)  ## Cast epsilon to python float
    
    @classmethod
    def _validate_k(cls, k: int) -> int:
        if not isinstance(k, (int, np.integer)):
            raise TypeError("k must be a valid number of neighbours (int)")
        if k < 1:
            raise ValueError("k must be a valid number of neighbours (>= 1)")
        return int(k) ## Cast k to python float

    @classmethod
    def _validate_de(cls, de: DEMethod) -> DEMethod:
        density_estimator = de.lower() 
        if density_estimator not in supported_de:
            raise ValueError("density_estimator is not supported")
        return density_estimator 
    
    @classmethod
    def _validate_regressor(cls, regressor: Regressor) -> Regressor:
        ## Verify if instance or class is passed
        if isinstance(regressor, supported_regressor):
            return regressor
        elif regressor in supported_regressor:
            return regressor() ## Create default regressor instance
        else:
            raise ValueError("regressor is not supported")

    @classmethod
    def _validate_max_iter(cls, max_iter: int) -> int:
        if not isinstance(max_iter, (int, np.integer)):
            raise TypeError("max_iterations must be a valid number (int)")
        if max_iter < 1:
            raise ValueError("max_iterations must be a valid number (>= 1)")
        return int(max_iter) 

    def _validate_fit(self) -> None:
        if self.psi is None:
            raise ValueError("Regression function has not been fitted")
    ## --------------------------------------------------------------------- ##

    ## ---------------------- Executes algorithm steps --------------------- ##
    def compute_cost_matrix(self, 
                            new_mu:      Array = None, 
                            sklearn_knn: bool  = True) -> Array:
        """
        Computes engineered cost matrix.

        Attributes:
        : k           : number of nearest neighbours
        : mu          : empirical measure,      of shape (N, d)
        : sklearn_knn : determines if using sklearn k-nn computation

        Returns:
        : C           : engineered cost matrix, of shape (N, N)
        """
        ## Determine if new measure is passed
        mu = new_mu if new_mu is not None else self.mu
        N = mu.shape[0]

        ## Compute standard cost matrix, based on squared euclidean distance
        C = cdist(mu, mu, metric = 'sqeuclidean')

        ## Determine indices of the k-nearest neighbours for each observation
        if sklearn_knn:
            nbrs = NearestNeighbors(n_neighbors = self.k, metric = 'precomputed')
            nbrs.fit(C)
            _, knn_idx = nbrs.kneighbors(C)
        else:
            knn_idx = np.argpartition(C, kth = self.k, axis = 1)[:, :self.k]

        ## Obtain maximum penalty for the exclusion zone, of shape (N, 1)
        L = C.max(axis = -1, keepdims = True)

        ## Build engineered cost matrix, broadcasting (N, 1) over (N, k)
        C[np.arange(N)[:, None], knn_idx] = L
        return C

    def compute_plan(self, new_C: Array = None) -> Array:
        """
        Computes optimal transport plan matrix.

        Attributes:
        : N     : number of observations, of shape (1, )
        : C     : cost matrix,            of shape (N, N)

        Returns:
        : gamma : optimal transport plan, of shape (N, N)
        """
        ## Determine if new cost matrix is passed
        C = new_C if new_C is not None else self.C

        ## Set uniform weights
        a = np.full(self.N, 1.0 / self.N)

        ## Compute entropically regularised optimal transport plan
        if self.epsilon > 0.0:
            ## Normalise C to remove dependence of epsilon on dataset
            return ot.sinkhorn(a          = a, 
                               b          = a, 
                               M          = C/C.max(), 
                               reg        = self.epsilon, 
                               numItermax = self.max_iterations) 
        ## Else, compute classical optimal transport solution
        else: 
            return ot.emd(a = a, 
                          b = a, 
                          M = C, 
                          numItermax = self.max_iterations)
   
    def compute_effort(self, 
                       new_gamma: Array = None, 
                       new_C:     Array = None
                       ) -> Array:
        """
        Compute unscaled transportation effort of each sample under the 
        optimal plan. By assuming uniform importance, we neglect to include
        uniform scaling in n, as this will not affect ranking.

        Attributes:
        : gamma : optimal transport plan,                    of shape (N, N)
        : C     : cost matrix,                               of shape (N, N)
        
        Returns:
        : t     : transportation effort of each observation, of shape (N, )
        """
        ## Determine if new transport plan and cost matrix are passed
        C     = new_C     if new_C     is not None else self.C
        gamma = new_gamma if new_gamma is not None else self.gamma

        ## Compute unscaled transportation efforts
        return (gamma * C).sum(axis = -1)
   
    def compute_scores(self, t: Array) -> Array:
        """
        Obtains normalised and generalisable anomaly scores using the 
        distribution function of transport efforts. This is achieved by first 
        estimating a smooth density with default Gaussian kernel, and then 
        numerical integration.

        Attributes:
        : t      : sample transportation efforts, of shape (N, )

        Returns:
        : scores : sample anomaly scores,         of shape (N, )
        """
        ## Create a uniform grid and compute grid spacing
        t_grid = np.linspace(t.min(), t.max(), self.bins)
        dt = t_grid[1] - t_grid[0] 
        
        ## Estimate density function with kernel density estimation
        if self.density_estimator == "scipy_kde":
            kde = gaussian_kde(t, bw_method = self.h) 
            pdf = kde(t_grid)
        elif self.density_estimator == "sklearn_kde":
            kde = KernelDensity(bandwidth = self.h).fit(t[:, None])
            pdf = np.exp(kde.score_samples(t_grid[:, None]))

        ## Estimate distribution function with numerical integration
        cdf = np.cumsum(pdf) * dt
        cdf /= cdf[-1]

        ## Compute anomaly score for each observation
        return np.interp(x = t, xp = t_grid, fp = cdf)
    ## --------------------------------------------------------------------- ##

    ## ---------------------- Runs the MROT algorithm ---------------------- ##
    def run_mrot(self, 
                 new_mu:      Array = None, 
                 sklearn_knn: bool = True
                 ) -> MROTResult:
        """
        Perform each step of the MROT algorithm for the given measure. 

        Attributes:
        : mu          : empirical measure,                    of shape (N, d)
        : sklearn_knn : determines if using sklearn k-nn computation

        Returns:
        : C      : cost matrix,                               of shape (N, N)
        : gamma  : optimal transport plan,                    of shape (N, N)
        : scores : anomaly scores,                            of shape (N, )
        : t      : transportation effort of each observation, of shape (N, )
        """

        ## Determine if new measure is passed
        mu = new_mu if new_mu is not None else self.mu

        ## Get engineered cost matrix
        C = self.compute_cost_matrix(new_mu = mu, sklearn_knn = sklearn_knn)

        ## Get optimal transport plan
        gamma = self.compute_plan(new_C = C)

        ## Get pointwise transportation effort
        t = self.compute_effort(new_gamma = gamma, new_C = C)

        ## Get pointwise anomaly scores
        scores = self.compute_scores(t)

        return C, gamma, scores, t

    def fit_model(self, 
                  new_mu:     Array = None, 
                  new_scores: Array = None
                  ) -> None:
        """
        Fits non-linear regression map from observation to anomaly scores.

        Attributes:
        : mu     : empirical measure,     of shape (N, d)
        : scores : sample anomaly scores, of shape (N, )
        """

        ## Determine if new measure or score is passed
        mu     = new_mu     if new_mu     is not None else self.mu
        scores = new_scores if new_scores is not None else self.scores

        ## Fit the regression function
        self.psi =  self.regressor.fit(mu, scores)

    def fit(self, sklearn_knn: bool = True) -> None:
        """
        Runs the MROT algorithm to obtain anomaly scores for given measure. 
        Fits the regression function between the empirical measure and the
        computed anomaly scores.

        Attributes:
        : mu          : empirical measure,                    shape (N, d)
        : sklearn_knn : determines if using sklearn k-nn computation
        : C           : cost matrix,                          shape (N, N)
        : gamma       : optimal transport plan,               shape (N, N)
        : scores      : anomaly scores,                       shape (N, )
        """
        ## Fit computed quantities from the MROT algorithm
        self.C, self.gamma, self.scores, self.efforts = self.run_mrot(
            sklearn_knn = sklearn_knn
        )

        ## Fit regression model
        self.fit_model()
    ## --------------------------------------------------------------------- ##

    ## ---------------------- Predicts Anomaly Scores ---------------------- ##
    def predict(self, new_mu: Array) -> Array:
        """
        Returns anomaly scores for a new observation with N' samples.

        Arguments:
        : new_mu : new measure,             of shape (N', d)

        Returns:
        : preds : predicted anomaly scores, of shape (N', )
        """

        ## Verify model and predict anomaly scores
        self._validate_fit()
        return self.psi.predict(new_mu)
    ## --------------------------------------------------------------------- ##
## ------------------------------------------------------------------------- ##

###############################################################################
###                            Projection Method                            ###
###############################################################################

##  --- Subspace Mass Repulsive Optimal Transport (SMROT) Implementation --- ##

class SMROT(MROT):
    """ 
    Implements the SMROT algorithm via the following four steps,

    Step 1. Project the measure into K uniformly sampled subspaces
    Step 2. Run MROT on each projected measure and obtain anomaly scores
    Step 3. Aggregate results to obtain an approximate projection score.
    Step 4. Fit a regression model which maps observations to an anomaly score

    Note, we default the entropic regularisation penalty to 0 to reduce 
    approximation error of the scores - but in practice set it to the same 
    default as MROT.

    Arguments:
    : mu                : empirical measure,      of shape (N, d) 
    : epsilon           : entropic regularisation penalty
    : k                 : no. of nearest neighbours that define exclusion zone
    : density_estimator : density estimation method
    : regressor         : model which maps observations to anomaly scores
    : max_iterations    : maximum number of iterations used to compute OT plan
    : name              : optional naming of instance
    
    : K                 : number of sampled projections
    : agg               : aggregation method
    : store_slices      : determines if all computed scores are stored

    : N                 : number of observations
    : d                 : dimension of observations
    
    Placeholder attributes:
    : C                 : cost matrix,            of shape (N, N)
    : gamma             : optimal transport plan, of shape (N, N)
    : scores            : anomaly scores,         of shape (N, )
    : efforts           : transportation efforts, of shape (N, )
    : psi               : mapping from observations to anomaly score 
    : all_scores        : all computed scores across projections
    """

    ## ------------------- Initialises the SMROT solution ------------------ ##
    def __init__(self,
                 mu:                Array,
                 epsilon:           float                 = 0.0, 
                 k:                 int                   = 40,   
                 density_estimator: DEMethod              = "scipy_kde", 
                 regressor:         Regressor             = XGBoost,
                 max_iterations:    int                   = 5000,
                 name:              str | None            = None,

                 K:                 int                   = int(1e3),
                 agg:               Optional[Aggregation] = None,
                 store_scores:      bool                  = False
                 ) -> None: 

        ## ----------------- Inherit methods and properties ---------------- ##
        super().__init__(mu, 
                         epsilon           = epsilon, 
                         k                 = k, 
                         density_estimator = density_estimator,
                         regressor         = regressor,
                         max_iterations    = max_iterations,
                         name              = name)

        ## ------------------------- Set attributes ------------------------ ##
        self.K            = self._validate_K(K)
        self.agg          = self._validate_agg(agg) if agg else Aggregation()
        self.store_scores = self._validate_store_scores(store_scores)
        ## ----------------------------------------------------------------- ##

        ## ---------------------- Create placeholders ---------------------- ##
        self.all_scores: PlaceholderArray = None
        ## ----------------------------------------------------------------- ##
    ## --------------------------------------------------------------------- ##

    ## ------------------------- Validation helpers ------------------------ ##
    @classmethod
    def _validate_K(cls, K: int) -> int:
        if not isinstance(K, (int, np.integer)):
            raise TypeError("K must be a valid number of projections (int)")
        if K < 1:
            raise ValueError("K must be a valid number of projections (>= 1)")
        return int(K)
    
    @classmethod
    def _validate_agg(cls, agg: Aggregation) -> Aggregation:
        if agg.name not in supported_aggregations:
            raise ValueError("aggregation method is not supported")
        return agg
    
    @classmethod
    def _validate_store_scores(cls, store_scores: bool) -> bool:
        if not isinstance(store_scores, (bool, np.bool_)):
            raise TypeError("store_scores must be a boolean")
        return bool(store_scores)
    ## --------------------------------------------------------------------- ##

    ## ------------------------ Projects the measure ----------------------- ##
    def get_projection_vectors(self) -> Array:
        """ 
        Uniformly samples K directions vectors in d dimensions from the surface 
        of the unit sphere in R^{d-1}. The random vectors have elements sampled 
        iid from the standard normal distribution and are then normalised to 
        remove radial component. This is a special case of sampling subspaces.

        Attributes:
        : d : dimension of the measure
        : K : number of projections

        Returns: 
        : projection_vectors : K sampled vectors, each of shape (d, 1) 
        """
        ## Create direction vectors, (K, d, 1)
        projection_vectors = np.random.randn(self.K, self.d, 1)
        
        ## Compute norm of each direction vector, (K, 1, 1)
        norm = np.linalg.norm(
            projection_vectors, 
            axis     = 1, 
            keepdims = True
        )
        return projection_vectors / norm ## (K, d, 1)

    def get_bagged_subspaces(self, d_sub: int) -> Array:
        """ 
        Uniformly sample a set of d_sub out of d features which span a 
        d_sub dimensional subspace K times.

        Attributes:
        : d_sub : dimension of sampled subspace, number of selected features
        : d     : dimension of measure, total number of features
        : K     : number of subspaces

        Returns: 
        : subspaces : K sampled subspace indices, each of shape (d_sub) 
        """

        ## Verify a subdimension has been requested
        assert d_sub <= self.d, "d_sub cannot exceed ambient dimension"

        ## Create K random rankings of each feature and take the top d_sub
        features = np.random.rand(self.K, self.d)
        return features.argsort(axis = -1)[:, :d_sub] # (K, d_sub)

    def get_random_subspaces(self, d_sub: int) -> Array:
        """ 
        Uniformly sample a d_sub dimensional subspace from the d dimensional
        Grassmann manifold K times. Each subspace is created by elements 
        sampled iid from the standard normal distribution, from which the QR
        decomposition is computed to extract an orthonormal basis from the
        semi-orthogonal Q. 

        Attributes:
        : d_sub : dimension of sampled subspace
        : d     : dimension of measure
        : K     : number of subspaces

        Returns: 
        : subspaces : K sampled subspaces, each of shape (d, d_sub) 
        """
        ## Create matrix of shape (K, d, d_sub)
        X = np.random.randn(self.K, self.d, d_sub)

        ## Extract K semi-orthogonal matrices Q
        Q,_ = np.linalg.qr(X)
        return Q ## (K, d, d_sub)
    
    def project_measure(self, d_sub: int = 1, bag: bool = False) -> Array: 
        """
        Projects the measure onto K uniformly sampled one-dimensional 
        subspaces.

        Attributes:
        : d_sub              : subspace dimension
        : bag                : determines if feature bagging
        : mu                 : empirical measure,               of shape (N, d)
        : projection_vectors : sampled directions vectors,   of shape (K, d, 1)
        : indices            : sampled feature indices,     of shape (K, d_sub)
        : subspaces          : sampled subspaces,        of shape (K, d, d_sub) 

        Returns:
        : projected_measures : K projected measures,   each of shape (N, d_sub) 
        """

        if d_sub == 1:
            ## Project onto each randomly sampled direction vector 
            ## (N, d) @ (K, d, 1) = (K, N, 1)
            projection_vectors = self.get_projection_vectors()
            projected_measures = self.mu[None, :, :] @ projection_vectors

        elif bag:
            ## Project into each subspace spanned by randomly sampled features
            ## (N, K, d_sub) -> (K, N, d_sub)
            indices = self.get_bagged_subspaces(d_sub = d_sub)
            projected_measures = np.transpose(
                self.mu[:, indices], 
                axes = (1, 0, -1)
            ) 

        else:
            ## Project into each randomly sampled subspace 
            ## (N, d) @ (K, d, dsub) = (K, N, d_sub)
            subspaces = self.get_random_subspaces(d_sub = d_sub) 
            projected_measures = self.mu[None, :, :] @ subspaces
            
        return projected_measures
    ## --------------------------------------------------------------------- ##

    ## ---------------------- Runs the SMROT algorithm --------------------- ##
    def _run_projection(
            self, 
            current_mu:  Array, 
            sklearn_knn: bool = True,
            use_effort:  bool = False
        ) -> Array:
        """
        Define the projection process separately for 
        """
        _, _, scores, efforts = self.run_mrot(
            new_mu = current_mu, sklearn_knn = sklearn_knn
        )
        return efforts if use_effort else scores

    def _run_chunk(
            self, 
            idx_chunk:   Array, 
            current_mus: Array, 
            sklearn_knn: bool = True,
            use_effort:  bool = False
        ) -> list:
        """ 
        Batched per-worker so joblib only pickles once per chunk, not
        per projection.
        """
        return [self._run_projection(current_mus[i], sklearn_knn, use_effort) 
                for i in idx_chunk]

    def contrast_projection(
            self, 
            current_mu:  Array, 
            sklearn_knn: bool = True
        ) -> Array:
        """
        Returns raw transportation effort and contrast weight for a projection.
        Method defined for safe joblib use. 

        Attributes:
        : current_mu  : projected measure,      of shape (N, d_sub)
        : sklearn_knn : determines if using sklearn k-nn computation

        Returns:
        : efforts : raw transportation efforts, of shape (N, )
        : weight  : contrast weight for this projection
        """
        _, _, _, efforts = self.run_mrot(
            new_mu = current_mu, sklearn_knn = sklearn_knn
        )

        x = efforts.reshape(-1, 1)
        g1 = GaussianMixture(n_components = 1)
        g2 = GaussianMixture(n_components = 2)
        g1.fit(x)
        g2.fit(x)
        weight = max(g1.bic(x) - g2.bic(x), 0)

        return efforts, weight

    def fit_contrast_weighted(self,
                              d_sub:       int  = 1,
                              bag:         bool = True,
                              sklearn_knn: bool = True,
                              n_jobs:      int  = 1
                              ) -> None:
        """
        Fit contrast weighted method across all projections.
        """
        projected_measures = self.project_measure(d_sub = d_sub, bag = bag)

        if n_jobs == 1:
            results = [
                self.contrast_projection(projected_measures[l], sklearn_knn)
                for l in range(self.K)
            ]
        else:
            results = Parallel(n_jobs = n_jobs, backend = "loky")(
                delayed(self.contrast_projection)(projected_measures[l], sklearn_knn)
                for l in range(self.K)
            )

        efforts_list, weight_list = zip(*results)
        self.all_scores = np.stack(efforts_list, axis = -1)   # (N, K)
        self.weights = np.array(weight_list)                  # (K, )

        norm = self.weights.sum()
        if norm == 0:
            raise ValueError("Exclusion leaves nothing to average")

        normalised_weights = self.weights / norm
        self.scores = self.compute_scores(self.all_scores @ normalised_weights)
        self.fit_model(new_scores = self.scores)

    @staticmethod
    def get_available_cores() -> int:
        """
        Returns usable cores.
        """
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:
            return os.cpu_count() or 1
        
    def fit(self, 
            d_sub:          int           = 1, 
            fit_regression: bool          = True, 
            bag:            bool          = False, 
            use_effort:     bool          = False, 
            sklearn_knn:    bool          = True,
            manually_agg:   bool          = False,
            n_jobs:         int           = 1,
            n_chunks:       Optional[int] = None
        ) -> None: 
        """
        Runs the SMROT algorithm and obtain a proxy to the MROT anomaly scores 
        for the given measure. Enables a variety of sampling and aggregation 
        techniques.

        Attributes:
        : d_sub              : subspace dimension
        : fit_regression     : determines if a regression function is fit
        : bag                : determines if feature bagging or random sampling
        : use_effort         : determines if aggregation is based on raw effort
        : sklearn_knn        : determines if using sklearn k-nn computation
        : manually_agg       : determines if aggregation is to be skipped
        : n_jobs             : number of parallel workers
        : n_chunks           : number of parallel blocks, defaults to n_jobs

        : mu                 : empirical measure,               of shape (N, d)
        : projected_measures : projected measures,       of shape (K, N, d_sub) 
        : scores             : aggregated anomaly scores,        of shape (N, )
        """

        ## Get randomly projected measures
        projected_measures = self.project_measure(d_sub = d_sub, bag = bag)

        ## Splitting this up so that we can benchmark it
        if n_jobs == 1:
            results = [
                self._run_projection(
                    projected_measures[iteration],
                    sklearn_knn = sklearn_knn,
                    use_effort = use_effort
                )
                for iteration in tqdm(range(self.K), desc = "Projections", leave = False)
            ]
        else:
            n_chunks = n_chunks or n_jobs
            chunks = np.array_split(np.arange(self.K), n_chunks)
                        
            ## Independent OT solves
            chunked_results = Parallel(n_jobs = n_jobs, backend = "loky")(
                delayed(self._run_chunk)(chunk, projected_measures, sklearn_knn, use_effort) 
                for chunk in chunks
            )
            results = [r for chunk_result in chunked_results for r in chunk_result]

        ## Single allocation, (N, K))
        self.all_scores = np.stack(results, axis = -1)

        if manually_agg:
            return
        elif self.agg.name == "mc":
            self.scores = self.all_scores.mean(axis = -1)
        else:
            ## Compute quantile ranges
            lower_quantiles, upper_quantiles = np.percentile(
                self.all_scores, 
                [self.agg.lower_exclusion, 
                100 - self.agg.upper_exclusion],
                axis = -1
            )[:, :, None]

            ## Exclude outlying score
            mask = (lower_quantiles <= self.all_scores) & \
                    (self.all_scores <= upper_quantiles) 
        
            ## Verify sufficient projections used
            projections = np.sum(mask, axis = -1)
            if np.any(projections < 1):
                raise ValueError(
                    f"Exclusion percentage leaves no values to average"
                )
            else:   
                self.scores = np.sum(self.all_scores * mask, axis = -1) / projections
            
        if False:
            ## Carry out the aggregation collection procedure on each projection
            for iteration in range(self.K):
                ## Set current projected measure
                current_mu = projected_measures[iteration]

                ## Compute efforts and scores for this projection using MROT
                _, _, current_scores, current_efforts = self.run_mrot(
                    new_mu = current_mu, sklearn_knn = sklearn_knn
                )
                if use_effort: 
                    current_scores = current_efforts

                ## Initialise aggregation method
                if iteration == 0:
                    if self.agg.name == "mc":
                        aggregation = MonteCarloAggregation(
                            current_scores, 
                            store_scores = self.store_scores
                        )
                    elif self.agg.name == "custom":
                        aggregation = CustomAggregation(
                            current_scores,
                            lower_exclusion = self.agg.lower_exclusion,
                            upper_exclusion = self.agg.upper_exclusion
                        )
                ## Collect current set of scores
                else: 
                    aggregation(current_scores)

            ## Aggregate over each projection, ensure scores are normalised
            self.scores, self.all_scores = aggregation.result()

        ## Normalise efforts
        if use_effort: 
            self.efforts = self.scores
            self.scores  = self.compute_scores(self.scores)

        ## Fit regression model
        if fit_regression:
            self.fit_model() 
    ## --------------------------------------------------------------------- ##


## ------------------------------------------------------------------------- ##
