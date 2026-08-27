###############################################################################
###                                 Imports                                 ###
###############################################################################

from src.smrot import *
import os
import glob
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as Patch
import matplotlib.colors as mcolors
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

###############################################################################
###                          Experiments Definition                         ###
###############################################################################

## --------------------- Experimental Management Class --------------------- ##

class Experiment():
    """ Generates synthetic data and visualisations for very early scaling 
    studies, the data generation logic is still used for the formalised
    experiments.

    Arguments:
    : generate_on_init   : determines if data generated on initialisation
    : normal_colour      : colouring of normal samples
    : anomalous_colour   : colouring of for anomalous samples
    : transport_colour   : colouring for mass transport 
    : heatmap_colour     : heatmap colour scale
    : figsize            : figure size

    Attributes:
    : data               : generated gaussian dataset
    """

    ## ---------------------- Initialises the Manager ---------------------- ##
    def __init__(self, 
                 generate_on_init: bool            = False,
                 plot_on_gen:      bool            = False,
                 data_spec:        DataSpec | None = None,
                 normal_colour:    str             = "#35A7FF", 
                 anomalous_colour: str             = "#E94F37",
                 transport_colour: str             = "#c6c7c4",
                 heatmap_colour:   str             = "Reds", 
                 figsize:          tuple           = (7, 6),
                 random_state:     bool            = None,
                 root:             str             = ""
        ) -> None:
        
        ## ------------------------- Set attributes ------------------------ ##
        self.data_spec     = data_spec if data_spec is not None else DataSpec()
        self.plot_on_gen        = plot_on_gen
        self.normal_colour      = normal_colour
        self.anomalous_colour   = anomalous_colour
        self.transport_colour   = transport_colour
        self.heatmap_colour     = heatmap_colour 
        self.figsize            = figsize
        self.random_state       = random_state
        ## ----------------------------------------------------------------- ##

        ## ---------------- Generate data sets if requested ---------------- ##
        self.data: Data = self.generate_data() if generate_on_init else None
        ## ----------------------------------------------------------------- ##

        ## ------------------------ System settings ------------------------ ##
        self.root = root
        ## ----------------------------------------------------------------- ##

        ## ----------------------- Aesthetic settings ---------------------- ##
        self.blue     = "#0000CD"
        self.darkblue = "#000080"
        self.red      = "#DA4167"
        self.orange   = "#FA7921"
        self.yellow   = "#fe9920"
        self.white    = "#eef0f2" #"#C6C7C4"
        self.mauve    = "#907f9f"
        self.slate    = "#a4a5ae"
        self.ash      = "#b0c7bd"
        self.rg_cmap = mcolors.LinearSegmentedColormap.from_list(
            "red_green",
            ["#ff0000", "#00ff00"]
        )
        self.bm_cmap = mcolors.LinearSegmentedColormap.from_list(
            "blue_magenta",
            [self.normal_colour, self.anomalous_colour]
        )
        self.mb_cmap = mcolors.LinearSegmentedColormap.from_list(
            "magenta_blue",
            [self.anomalous_colour, self.normal_colour]
        )
    ## --------------------------------------------------------------------- ##

    ## ---------------------- Generate synthetic data ---------------------- ##
    
    def generate_data(
            self, 
            new_spec:          DataSpec = None, 
            new_random_state:  int      = None
            ) -> Data:
        """ 
        Generates independent synthetic gaussian data. Anomalous signal is 
        limited to axis-alligned isotrophic mean shifts.

        Arguments:
        : new_spec         : alternative data specification
        : new_random_state : seed information

        Returns:
        : data             : labelled generated dataset, of shape (n + m, d)

        """

        ## Set passed seed
        random_state = new_random_state if new_random_state is not None else self.random_state
        np.random.seed(seed = random_state)

        ## Verify if new specification passed
        data_spec = new_spec if new_spec is not None else self.data_spec
        
        ## Unpack data specification
        n                  = data_spec.n
        m                  = data_spec.m
        d                  = data_spec.d
        normal_mean        = data_spec.normal_mean
        anomalous_mean     = data_spec.anomalous_mean
        normal_variance    = data_spec.normal_variance
        anomalous_variance = data_spec.anomalous_variance

        ## Set covariance between samples to zero
        I = np.identity(d)

        ## Sample n normal observations
        if np.isscalar(anomalous_mean):
            x = np.random.multivariate_normal(mean = [normal_mean] * d, 
                                        cov = normal_variance * I, 
                                        size = n)

            ## Sample m anomalous observations
            y = np.random.multivariate_normal(mean = [anomalous_mean] * d, 
                                        cov = anomalous_variance * I, 
                                        size = m)
        elif len(anomalous_mean) == d:
            x = np.random.multivariate_normal(mean = [normal_mean] * d, 
                                        cov = normal_variance * I, 
                                        size = n)

            ## Sample m anomalous observations
            y = np.random.multivariate_normal(mean = anomalous_mean, 
                                        cov = anomalous_variance * I, 
                                        size = m)
        else:
            raise ValueError(f"Anomalous mean is not of an expected length: {len(anomalous_mean)}")
            
        ## Assemble synthetic dataset
        data =  Data(np.vstack([x, y]), n, m, d)
        if self.plot_on_gen:
            self.plot_synthetic_data()
        return data
    ## --------------------------------------------------------------------- ##

    ## ------------------- Plotting experimental results ------------------- ##
    def plot_synthetic_data(self, 
                            new_data: Data         = None,
                            scores:   Array        = None,
                            fig:      Figure       = None,
                            ax:       Axes         = None, 
                            tag:      str          = "",
                            legend:   bool         = False,
                            title:    bool         = False,
                            grid:     bool         = False,
                            alpha:    float | None = None
                            ) -> Plot:
        """
        Plots a scatter plot of synthetic data. This function assumes samples 
        are ordered n normal, then m anomalous and requires the data to be 
        either one or two dimensional.
        
        Arguments:
        : new_data : labelled dataset
        : scores   : anomaly score for each sample
        : fig      : figure where plotting occurs
        : ax       : axes for this plot
        : tag      : indicates if plotting MROT or SMROT solution
        """      
        ## Determine if a new dataset is passed
        labelled_data = new_data if new_data is not None else self.data
        if labelled_data is not None:
            data = labelled_data.measure 
            n    = labelled_data.n
            m    = labelled_data.m
            d    = labelled_data.d
        else:
            raise RuntimeError("No data exists to plot")
        
        ## Validate dataset dimensions
        if d > 2: return fig, ax
        
        ## Create new axis if necessary
        if ax is None: 
            fig, ax = plt.subplots(figsize = self.figsize)
        elif fig is None:
            fig = ax.get_figure()

        ## ---------------- Plot data without anomaly scores --------------- ##
        if scores is None:
            if d == 2:
                ax.scatter(data[:n, 0], 
                           data[:n, 1], 
                           s     = 6, 
                           color = self.normal_colour, 
                           label = f"Normal {tag}",
                           alpha = alpha)
                ax.scatter(data[n:, 0], 
                           data[n:, 1], 
                           s     = 6, 
                           color = self.anomalous_colour, 
                           label = f"Anomalous {tag}",
                           alpha = alpha)
            else:
                ax.scatter(data[:n], 
                           np.zeros(n), 
                           s     = 6, 
                           color = self.normal_colour, 
                           label = f"Normal {tag}")
                ax.scatter(data[n:], 
                           np.zeros(m), 
                           s     = 6, 
                           color = self.anomalous_colour, 
                           label = f"Anomalous {tag}")
            if title:
                ax.set_title("Normal vs Anomalous Samples in Toy Gaussian Data", 
                            fontsize = 14)
            if legend:
                ax.legend([Patch.Patch(color = self.normal_colour), 
                        Patch.Patch(color = self.anomalous_colour)],
                        ["Normal samples", 
                        "Anomalous samples"], 
                        loc            = "upper center",  
                        bbox_to_anchor = (0.5, -0.05), 
                        ncol           = 2, 
                        frameon        = False)
            if grid:
                ax.grid(alpha = 0.2)
            return fig, ax
     
        ## --------------- Plot anomaly scores of each sample -------------- ##
        else:
            if d == 2:
                sc = ax.scatter(data[:, 0], 
                                data[:, 1], 
                                s     = 6, 
                                c     = scores, 
                                cmap  = self.bm_cmap, 
                                norm = mcolors.PowerNorm(gamma = 0.3),
                                label = f"Samples {tag}")
            else:
                sc = ax.scatter(data, 
                                np.zeros(n + m), 
                                s     = 6, 
                                c     = scores, 
                                cmap  = self.bm_cmap, 
                                norm = mcolors.PowerNorm(gamma = 0.3), 
                                label = f"Samples {tag}")
 
            fig.colorbar(sc, ax = ax, label = "Anomaly Score")
            return fig, ax

    def plot_scores_distribution(self, 
                                 scores:   Array, 
                                 labels:   Array  = None,
                                 new_data: Data   = None, 
                                 fig:      Figure = None,
                                 ax:       Axes   = None, 
                                 tag:      str = "") -> Plot:
        """
        Plots the distribution of anomaly scores in normal against anomalous 
        data. This function assumes samples are ordered n normal, then m 
        anomalous.
        
        Arguments:
        : scores   : anomaly score for each sample
        : new_data : labelled dataset containing the split of normal/anamolous
        : fig      : figure where plotting occurs
        : ax       : axes for this plot
        : tag      : indicates if plotting MROT or SMROT solution
        """

        ## Seperate normal and anomalous points
        if labels is not None:
            normal_scores    = scores[labels == 0]
            anomalous_scores = scores[labels == 1]
        else:
            ## Determine if a new dataset is passed
            labelled_data = new_data if new_data is not None else self.data
            if labelled_data is not None: 
                n = labelled_data.n
                m = labelled_data.m
            else: 
                raise RuntimeError("No data exists to plot")
            normal_scores    = scores[:n]
            anomalous_scores = scores[n:]

        ## Create new axis if necessary
        if ax is None: 
            fig, ax = plt.subplots(figsize = self.figsize)

        ## Fit and plot curve of the normal score distribution
        xx = np.linspace(0, 1, 400)
        kde_normal = gaussian_kde(normal_scores)
        ax.plot(xx, 
                kde_normal(xx), 
                color = self.normal_colour, 
                label = f"Normal {tag}")
        
        ## Fit and plot curve of the anomalous (if present) score distribution
        if len(anomalous_scores) > 0:
            kde_anomalous = gaussian_kde(anomalous_scores)
            ax.plot(xx, 
                    kde_anomalous(xx), 
                    color = self.anomalous_colour, 
                    label = f"Anomalous {tag}")
        
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Density")
        
        # ax.legend()
        ax.legend([Patch.Patch(color = self.normal_colour), 
                   Patch.Patch(color = self.anomalous_colour)],
                   ["Normal samples", 
                    "Anomalous samples"], 
                    loc            = "upper center",  
                    bbox_to_anchor = (0.5, -0.1), 
                    ncol           = 2, 
                    frameon        = False)
        return fig, ax
    ## --------------------------------------------------------------------- ##

    ## ------------------------ Additional plotting ------------------------ ##
    def plot_heatmap(self, M : Array, label: str, title: str) -> None:
        ## Plots a heatmap over a matrix comparing observations
        # : M     : matrix comparing samples with shape (N, N)
        # : label : metric of comparison
        # : title : title of heatmap

        plt.figure(figsize = self.figsize)

        plt.imshow(M, 
                   cmap = self.mb_cmap)#, 
                #    norm = mcolors.PowerNorm(gamma = 0.1))
        cb = plt.colorbar(label = label)
        cb.outline.set_visible(False)

        plt.xlabel("Target index")
        plt.ylabel("Source index")
        # plt.title(title)

        ax = plt.gca()
        for spine in ax.spines.values():
            spine.set_visible(False)

        plt.tight_layout()
        return ax.get_figure(), ax

    def plot_cost(self, C: Array, title: str = "Engineered cost matrix"
                  ) -> None:
        ## Plots a cost matrix
        # : C     : cost matrix
        # : title : type of cost matrix
        self.plot_heatmap(M = C, label = "Transport cost", title = title)

    def plot_transport_plan(self, 
                            gamma: Array, 
                            title: str = "Transport plan matrix"
                            ) -> None:
        ## Plot a transport plan matrix
        # : gamma : transport plan matrix
        # : title : type of cost matrix
        self.plot_heatmap(M = gamma, label = "Transported mass", title = title)
        
    def plot_transport(self, gamma: Array, new_data: Data = None) -> None:
        ## Visualise movement of mass via the transport plan, assuming 2D data
        # : gamma    : transport plan matrix
        # : new_data : tuple of the form (n, data)

        if new_data is not None:
            n, data = new_data.n, new_data.measure
        else:
            n, data = self.data.n, self.data.measure

        fig = plt.figure(figsize = self.figsize)

        ## Get number of total samples
        N = data.shape[0]

        ## Obtain only the movements of maximal mass for each sample
        i_idx = np.arange(N)
        j_idx = np.argmax(gamma, axis = -1)
        
        ## Plot an arrow showing the maximal transport from each sample
        lines = np.stack([data[i_idx, 0], data[i_idx, 1], 
                          data[j_idx, 0], data[j_idx, 1]], 
                          axis = -1)
        for x1, y1, x2, y2 in (lines):
            plt.arrow(x1, y1, 
                      x2 - x1, y2 - y1, 
                      color                = self.transport_colour, 
                      alpha                = 0.25, 
                      width                = 0.0005, 
                      head_width           = 0.05, 
                      length_includes_head = True)
            
        ## Plot each sample
        plt.scatter(data[:n, 0], 
                    data[:n, 1], 
                    s     = 6, 
                    color = self.normal_colour, 
                    label = "Normal Samples")
        plt.scatter(data[n:, 0], 
                    data[n:, 1], 
                    s     = 6, 
                    color = self.anomalous_colour,
                    label = "Anomalous Samples")
                    
        # plt.title("Transport plan (Maximal direction)")
        ax = plt.gca()
        ax.legend([Patch.Patch(color = self.normal_colour), 
                   Patch.Patch(color = self.anomalous_colour)],
                   ["Normal samples", 
                    "Anomalous samples"], 
                    loc            = "upper center",  
                    bbox_to_anchor = (0.6, 0.1), 
                    ncol           = 2, 
                    frameon        = False)
        return fig, ax
    ## --------------------------------------------------------------------- ##

    def _validate_dimension(self, data, expected_dimension):
        d = data.shape[1]
        if d != expected_dimension: 
            raise ValueError(f"Expected {expected_dimension}D data, got {d}D")

    def _scatter(self, x, y = None, **kwargs):
        if y is None: y = np.zeros_like(x)
        plt.scatter(x, y, **kwargs)
## ------------------------------------------------------------------------- ##
