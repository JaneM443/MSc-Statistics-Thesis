## -------------------------------- Imports -------------------------------- ##
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb

from numpy.typing import NDArray
from typing import Tuple, Literal, Optional, Self, Union, Sequence
from dataclasses import dataclass

from matplotlib.figure import Figure
from matplotlib.axes import Axes
## ------------------------------------------------------------------------- ##
 
## ------------------------ Define attribute typing ------------------------ ##
Array            = NDArray[np.float64] 
Plot             = Tuple[Figure, Axes]
MROTResult       = Tuple[Array, Array, Array, Array] 
PlaceholderArray = Optional[Array]

DEMethod         = Literal["scipy_kde", "sklearn_kde"]
AggregationName  = Literal["mc", "custom"] 
ExperimentType   = Literal["scaling", "adbench", "LHCO"]
## ------------------------------------------------------------------------- ##
 
## ----------------------- XGBoost Regression Wrapper ---------------------- ##
class XGBoost:
    """
    A wrapper for XGBoost (efficient and accurate for tabular data) to make it 
    compatible with the scikit-learn API. Written using code and 
    hyperparameters provided by Montesuma et. al.

    Parameters:
    : num_round : number of trees
    : max_depth : maximum depth of each boosted tree
    : eta       : learning rate
    : objective : loss function
    : params    : hyperparameters configured to scikit-learn interface
    : xgb       : trained model
    """

    ## --------------------- Initialises the regressor --------------------- ##
    def __init__(self,
                 max_depth: int   = 20,                
                 eta:       float = 0.1,
                 objective: str   = "binary:logistic", 
                 num_round: int   = 100
                ) -> None:

        ## ------------------------- Set attributes ------------------------ ##
        self.num_round: int                    = num_round
        self.params:    dict[str, float | str] = {
            'max_depth': max_depth,
            'eta':       eta,
            'objective': objective
        }
        ## ----------------------------------------------------------------- ##

        ## ---------------------- Create placeholders ---------------------- ##
        self.xgb: xgb.Booster | None = None
        ## ----------------------------------------------------------------- ##
    ## --------------------------------------------------------------------- ##

    ## --------------- Configures regressor to API interface --------------- ##
    def fit(self, X: Array, y: Array) -> Self:
        """
        Trains the model using the XGBoost API and returns the regressor 
        instance for the scikit-learn API.

        Attributes:
        : X    : empirical measure,     of shape (N, d)
        : y    : scores for each point, of shape (N, )

        Returns:
        : self : fitted regressor instance
        """
        dtrain   = xgb.DMatrix(X, label = y)
        self.xgb = xgb.train(
            self.params, 
            dtrain, 
            self.num_round
        )
        return self

    def predict(self, X: Array) -> Array:
        """
        Computes predicted scores for each point in X using the XGBoost API.

        Attributes:
        : X     : empirical measure, of shape (N, d)

        Returns:
        : preds : predictions,       of shape (N, )
        """

        ## Verify a trained model exists
        if self.xgb is None:
            raise ValueError("Regression function has not been fitted")

        ## Return predictions
        dtest = xgb.DMatrix(X)
        return self.xgb.predict(dtest)
    ## --------------------------------------------------------------------- ##

Regressor = GradientBoostingRegressor | XGBoost
## ------------------------------------------------------------------------- ##

## ----------------------------- Define support ---------------------------- ##
supported_aggregations = set(AggregationName.__args__)
supported_de           = set(DEMethod.__args__)
supported_regressor    = (GradientBoostingRegressor, XGBoost)
## ------------------------------------------------------------------------- ##
 
## -------------------------- Define data classes -------------------------- ##
@dataclass
class Aggregation:
    """
    Defines the necessary parameter configuration for an efficient Monte Carlo,
    or custom aggregation method.

    Attributes:
    : name            : aggregation method
    : lower_exclusion : lower bound of trimming
    : upper_exclusion : upper bound of trimming
    """

    ## ----------------- Define the aggregation parameters ----------------- ##
    name:            AggregationName = "mc"
    lower_exclusion: float = 0
    upper_exclusion: float = 0
    ## ----------------------------------------------------------------- ##

    ## ----------------------- Validate configuration ---------------------- ##
    def __post_init__(self):
        self.name = self.name.lower()
        if self.name not in supported_aggregations:
            raise ValueError("aggregation method is not supported")
        
    def __str__(self):
        return (f"{self.name}_lower={self.lower_exclusion}"
                           f"_upper={self.upper_exclusion}")
    ## ----------------------------------------------------------------- ##

@dataclass
class DataSpec: 
    """
    Configuration needed to generate synthetic gaussian dataset

    Attributes:
    : n                  : number of normal samples 
    : m                  : number of anomalous samples
    : d                  : dimension of samples
    : normal_mean        : d-dimensional mean centre for normal samples
    : anomalous_mean     : d-dimensional mean centre for anomalous samples
    : normal_variance    : variance of normal samples
    : anomalous_variance : variance of anomalous samples
    """
    n:                  int                           = 500
    m:                  int                           = 25 
    d:                  int                           = 2 
    normal_mean:        float                         = 0.0 
    anomalous_mean:     Union[float, Sequence[float]] = -3.0 
    normal_variance:    float                         = 0.25
    anomalous_variance: float                         = 0.01

    ## ------------------------ Output configuration ----------------------- ##
    def __str__(self):
        return (f"Dataset configuration:\n"
            f"\tn = {self.n}\n"
            f"\tm = {self.m}\n"
            f"\td = {self.d}\n"
            f"\tnormal mean = {self.normal_mean}"
            f", and variance = {self.normal_variance}\n"
            f"\tanomalous mean = {self.anomalous_mean}"
            f", and variance = {self.anomalous_variance}"
            )
    ## --------------------------------------------------------------------- ##

@dataclass
class Data:
    """
    Labelled dataset (empirical measure), containing first n normal then m 
    anomalous samples.

    Attributes:
    : meaure : dataset containing all samples, of shape (n + m, d)
    : n      : number of normal samples 
    : m      : number of anomalous samples
    : d      : dimension of samples
    """

    measure: Array 
    n:       int #! Replace with labels, or allow either
    m:       int #!
    d:       int

    ## --------------------- Validate labelled dataset --------------------- ##
    def __post_init__(self):
        size, dimension = self.measure.shape
        expected_size = self.n + self.m

        if size != expected_size:
            raise ValueError(
            f"Data size ({size}) doesn't match expected (n+m={expected_size})"
            )

        if dimension != self.d:
            raise ValueError(
            f"Data dimension ({dimension}) doesn't match (d = {self.d})"
            )
    ## ----------------------------------------------------------------- ##
## ------------------------------------------------------------------------- ##

## -------------------- Define score aggregation methods ------------------- ##
class MonteCarloAggregation():
    """ 
    Handles the collection and aggregation of anomaly scores across 
    projections. Initialised with the first set of score, then defines how to 
    collect and aggregate subsequent scores. This method defaults to an
    efficient implementation of a Monte Carlo rolling average.

    The constructor is called on the first projected set of scores, hence K = 1 
    at initialisation.

    Arguments:
    : scores       : set of anomaly scores for observations, of shape (N, ) 
    : N            : number of observations
    : store_scores : determines if projection scores are stored

    Attributes:
    : K            : number of seen projections
    : name         : aggregation method
    """
    ## -------------------- Initialises the aggregation -------------------- ##
    def __init__(self, 
                 scores:       Array, 
                 store_scores: bool = False
                 ) -> None:
        
        ## ------------------------- Set attributes ------------------------ ##
        self.scores       = scores
        self.store_scores = store_scores
        self.K            = 1 
        self.name         = "mc"
        ## ----------------------------------------------------------------- ##
    ## --------------------------------------------------------------------- ##

    ## ------------- Defines collection and aggregation methods ------------ ##
    def __call__(self, new_scores: Array) -> None:
        """
        Collect a new set of anomaly scores. If not storing scores, take K = 1.

        Attributes:
        : scores : current collection of anomaly scores, of shape (N, K)
        : K      : current number of projections seen
        """
        if self.store_scores:
            self.scores = np.column_stack((self.scores, new_scores)) 
        else: 
            self.scores += new_scores
            self.K += 1

    def aggregate_scores(self) -> Array:
        """ 
        Aggregate the current collection of anomaly scores, the mean across 
        each projection. If not storing scores, take K = 1.

        Attributes:
        : scores     : current collection of anomaly scores, of shape (N, K)
        : K          : current number of projections seen

        Returns:
        : agg_scores : aggregated anomaly scores,            of shape (N, )
        """
        if self.store_scores:
            return np.mean(self.scores, axis = -1)
        else:
            return self.scores / self.K

    def result(self) -> Tuple[Array, Array | None]:
        """
        Returns the current collection of anomaly scores and the result.

        Returns:
        : agg_scores : aggregated anomaly scores,            of shape (N, )
        : scores     : current collection of anomaly scores, of shape (N, K)
        """
        return self.aggregate_scores(), self.scores
    ## --------------------------------------------------------------------- ##

class CustomAggregation(MonteCarloAggregation):
    """ 
    Generalises the MC method by storing the scores computed for each 
    projection. These can be extracted for custom aggregation. This method will 
    exclude some lower and upper percentage of scores when averaging, 
    defaulting to the inter-quartile range.

    Arguments:
    : scores       : set of anomaly scores for observations, of shape (N, ) 
    : N            : number of observations

    Attributes:
    : name            : aggregation method
    : lower_exclusion : lower percentage of scores excluded from aggregation
    : upper_exclusion : upper percentage of scores excluded from aggregation
    """
    ## -------------------- Initialises the aggregation -------------------- ##
    def __init__(self, 
                 scores:          Array, 
                 lower_exclusion: float = 25.0,
                 upper_exclusion: float = 25.0
                 ) -> None:
        
        ## ----------------- Inherit methods and properties ---------------- ##
        super().__init__(scores, store_scores = True)
        ## ----------------------------------------------------------------- ##

        ## ------------------------- Set attributes ------------------------ ##
        self.name = "custom"
        self.lower_exclusion = lower_exclusion
        self.upper_exclusion = upper_exclusion
        ## ----------------------------------------------------------------- ##
    ## --------------------------------------------------------------------- ##

    ## ----------- Re-define collections and aggregation methods ----------- ##
    def __call__(self, new_scores: Array) -> None:
        """
        Collect a new set of anomaly scores. This method always stores all 
        seen scores as this is required for the aggregation.

        Attributes:
        : scores : current collection of anomaly scores, of shape (N, K)
        : K      : current number of projections seen
        """
        self.scores = np.column_stack((self.scores, new_scores))

    def aggregate_scores(self) -> Array:
        """ 
        Averages anomaly scores in the specified quantile range. The number of 
        scores used in the projection will be approximately 
        (100 - lower_exclusion - upper_exclusion)% of total projections, and 
        will not necessarily be the same for each observation.

        Attributes:
        : scores     : current collection of anomaly scores, of shape (N, K)
        : K          : current number of projections seen

        Returns:
        : agg_scores : aggregated anomaly scores,            of shape (N, )
        """
        ## Compute quantile range for each observation
        lower_quantiles, upper_quantiles = np.percentile(
            self.scores, 
            [self.lower_exclusion, 100 - self.upper_exclusion],
            axis = -1
        )[:, :, None] 
        
        ## Exclude outlying scores
        mask = (lower_quantiles <= self.scores) & \
               (self.scores <= upper_quantiles) 
        
        ## Determine number of projections used in aggregation
        projections = np.sum(mask, axis = -1)
        if np.any(projections < 1):
            raise ValueError(
                f"Exclusion percentage leaves no values to average"
                )
        else:   
            return np.sum(self.scores * mask, axis = -1) / projections
    ## --------------------------------------------------------------------- ##
## ------------------------------------------------------------------------- ##
