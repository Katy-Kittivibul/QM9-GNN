"""Deep ensemble of Gaussian predictions."""


def combine(means, variances):
    """Members' means and variances [M, N, tasks] -> one mean and variance [N, tasks].

    These are the first two moments of the equal-weight mixture of the members'
    Gaussians: total variance = average predicted variance + variance of the means
    (divided by M, not M - 1).
    """
    mean = means.mean(0)
    spread = ((means - mean) ** 2).mean(0)
    return mean, variances.mean(0) + spread
