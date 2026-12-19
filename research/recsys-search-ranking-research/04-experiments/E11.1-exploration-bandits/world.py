"""World simulator for a feed of perishable listings.

Tutorial summary
----------------
A feed shows ONE listing to each of U users per round.  There are K "slots" (listings that are
currently live).  In the DYNAMIC world each listing retires after a random (geometric) lifetime and
the slot is immediately refilled by a brand-new listing (cold start: nothing is known about it).
In the STATIONARY world the same K listings live forever (the classic bandit setting).

Everything random about the world (listing features, lifetimes, user stream, reward coin flips) is
pre-drawn from the *world* RNG BEFORE any policy acts.  Why: every policy then faces the identical
world (common random numbers), so differences between policies are not sampling noise of the world.

True click probability for user x on listing a with features z:
    logit p = B0 + q_a + x . W z ,   q_a = GAMMA * (w . z_a) + eps_a
q_a is the listing's hidden quality: partly predictable from its features (w . z_a, which is what a
content-based cold-start prior can learn, DropoutNet idea) and partly idiosyncratic (eps_a, which can
only be found by exposure).  x . W z is a user x listing interaction (what contextual bandits exploit).
"""
import numpy as np

DX, DZ = 3, 3            # user-feature and listing-feature dimensions
B0 = -2.2                # base logit (mean click prob roughly 0.12)
GAMMA = 0.8              # how much of quality is predictable from listing features
EPS_SD = 0.7             # idiosyncratic quality noise (unpredictable from features)
INTERACT_SD = 0.5        # strength of user x listing interaction
MEAN_LIFE = 40.0         # mean listing lifetime in rounds (dynamic world)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


class World:
    """Pre-draws a whole run.  Arrays (T rounds, U users, K slots):
    X[T,U,DX] users, Z[T,K,DZ] live listing features, UID[T,K] listing identity (changes at retirement),
    AGE[T,K] rounds since birth, P[T,U,K] true click prob, UR[T,U] uniform draws for rewards."""

    def __init__(self, seed, T=300, U=10, K=20, dynamic=True):
        rng = np.random.RandomState(seed)
        self.T, self.U, self.K, self.dynamic = T, U, K, dynamic
        # Fixed (per-run) ground-truth parameters, shared by all listings/users.
        self.w = rng.randn(DZ)
        self.W = INTERACT_SD * rng.randn(DX, DZ)
        self.X = rng.randn(T, U, DX)
        self.UR = rng.rand(T, U)
        self.Z = np.zeros((T, K, DZ))
        self.Q = np.zeros((T, K))
        self.UID = np.zeros((T, K), dtype=int)
        self.AGE = np.zeros((T, K), dtype=int)
        uid = 0
        for k in range(K):
            t = 0
            while t < T:
                # lifetime ~ geometric with mean MEAN_LIFE (min 3 rounds); stationary: lives forever
                life = T if not dynamic else int(max(3, rng.geometric(1.0 / MEAN_LIFE)))
                z = rng.randn(DZ)
                q = GAMMA * self.w.dot(z) + EPS_SD * rng.randn()
                end = min(T, t + life)
                self.Z[t:end, k] = z
                self.Q[t:end, k] = q
                self.UID[t:end, k] = uid
                self.AGE[t:end, k] = np.arange(end - t)
                uid += 1
                t = end
        inter = np.einsum('tud,de,tke->tuk', self.X, self.W, self.Z)
        self.P = sigmoid(B0 + self.Q[:, None, :] + inter)


# ---- value with shared (limited) demand -----------------------------------------------------
LISTING_CAP = 2   # one listing can convert at most this many users per round (it can only be rented once..)
ROUND_CAP = 4     # total conversions the market can absorb per round
def capped_value(conv_per_slot):
    """Shared demand: exposure piled on one listing is wasted once its capacity is hit, and the
    whole round has finite demand.  So concentrating all users on one listing costs value."""
    return min(ROUND_CAP, int(np.minimum(conv_per_slot, LISTING_CAP).sum()))
