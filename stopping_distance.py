"""Physics-based stopping distance and warning thresholds (all inputs configurable)."""
import config


def decel(mu=None, g=None):
    return (config.FRICTION_MU if mu is None else mu) * (config.GRAVITY if g is None else g)


def stopping_distance(v, t_r=None, mu=None, g=None):
    """D_stop = v*t_r + v^2/(2*mu*g). v in m/s."""
    v = max(0.0, float(v))
    t_r = config.REACTION_TIME_S if t_r is None else t_r
    return v * t_r + v * v / (2.0 * decel(mu, g))


def required_distance(v, t_latency=None, margin=None, **kw):
    """D_required = D_stop + v*t_latency + D_margin: how far before the zone the rider must be warned."""
    t_latency = config.LATENCY_S if t_latency is None else t_latency
    margin = config.MARGIN_M if margin is None else margin
    return stopping_distance(v, **kw) + max(0.0, v) * t_latency + margin


def ttc_threshold(v, **kw):
    v = float(v)
    return required_distance(v, **kw) / v if v > 0 else float("inf")
