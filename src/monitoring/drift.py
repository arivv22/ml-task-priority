from scipy.stats import ks_2samp
import numpy as np

def detect_drift(train_dist, live_dist, alpha=0.05):
    stat, p_value = ks_2samp(train_dist, live_dist)
    return p_value < alpha
