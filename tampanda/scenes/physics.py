"""Physical parameters of objects and contacts, with sources (from piperx_step1).

Friction in MuJoCo: for two touching geoms MuJoCo uses the element-wise
maximum of their friction vectors (MuJoCo docs, Modeling > Contact
parameters).  Finger pads therefore carry a low value (FINGER_FRICTION) and
each object the measured rubber-pad / material value, so max() picks the
object's value; the table is low as well.

    friction = (sliding mu, torsional [m], rolling [m])

Torsional friction bounds the moment about the contact normal, |tau| <= gamma * f_n
(soft-finger contact).  For a circular patch of radius a with uniform pressure
gamma = 2/3 * mu * a; a rubber pad on a flat face gives a ~ 1 cm, so gamma ~ 0.004 m.
"""

from typing import Tuple

# --- sliding friction, rubber gripper pad vs object surface -----------------
# cardboard 0.54-0.58, plastic 0.37-0.41: parallel gripper on a UR10, arXiv 2410.19660
# metal: rubber finger on aluminium 0.69 (Spiers et al., IEEE ToH 2019),
#        rubber on stainless steel 0.64 (Engineering ToolBox)
# ceramic, painted wood: no measured value found -> estimates, calibrate if needed
PAD_FRICTION = {
    "cardboard": 0.55,
    "paper_label": 0.55,    # paper label wrapped around a can
    "plastic": 0.40,
    "metal": 0.60,
    "ceramic": 0.50,        # estimate
    "wood": 0.50,           # estimate
}
TORSIONAL_FRICTION = 0.004          # [m]
ROLLING_FRICTION = 0.0001           # [m], MuJoCo default
FINGER_FRICTION = (0.1, 0.0, 0.0)   # low, so the object's value wins
TABLE_FRICTION = (0.3, 0.0, 0.0)    # low, objects carry their own value

# --- densities [kg/m^3] -------------------------------------------------------
WOOD_DENSITY = 600.0                # dowels, blocks (pine / beech 500-750)
PLASTIC_DENSITY = 900.0             # polypropylene

# --- contact solver -------------------------------------------------------------
# Defaults (pyramidal cone, impratio 1, no noslip) let grasped objects creep: a
# 97 g box held with 5 N per finger rotated 50 deg during a 3 cm/s lift.  Elliptic
# cones, a high impratio and noslip suppress the slip inherent to soft contacts;
# multiccd gives a flat pad several contact points (MuJoCo docs: Computation).
SOLVER = dict(cone="elliptic", impratio=10.0, noslip_iterations=3, multiccd=True)

# Stiff contacts for fingers and objects: MuJoCo averages solref / solimp of the
# two geoms; with the defaults a 10 N grip sank 3.8 mm per side into a 50 g block.
CONTACT_SOLREF = (0.004, 1.0)
CONTACT_SOLIMP = (0.99, 0.999, 0.0005, 0.5, 2.0)

# --- YCB objects ------------------------------------------------------------------
# Masses: published YCB values (Calli et al., IEEE RAM 2015).  YCB publishes no
# inertia: it comes from the CoACD collision meshes at uniform density.
YCB_MASSES = {
    "a_cups": 0.013, "foam_brick": 0.028, "gelatin_box": 0.097, "mug": 0.118,
    "mustard_bottle": 0.603, "potted_meat_can": 0.370, "pudding_box": 0.187,
    "sugar_box": 0.514, "tomato_soup_can": 0.349, "wood_block": 0.729,
    "master_chef_can": 0.414, "cracker_box": 0.411, "banana": 0.066,
    "bleach_cleanser": 1.131, "bowl": 0.147, "tuna_fish_can": 0.171,
}
# surface touched by the fingers -> PAD_FRICTION
YCB_MATERIALS = {
    "tomato_soup_can": "paper_label", "potted_meat_can": "metal", "master_chef_can": "paper_label",
    "tuna_fish_can": "metal", "mustard_bottle": "plastic", "bleach_cleanser": "plastic",
    "sugar_box": "cardboard", "gelatin_box": "cardboard", "pudding_box": "cardboard",
    "cracker_box": "cardboard", "mug": "ceramic", "bowl": "ceramic", "wood_block": "wood",
    "foam_brick": "plastic", "a_cups": "plastic", "banana": "plastic",
}
YCB_DEFAULT_MASS = 0.2


def object_friction(material: str, rolling: float = ROLLING_FRICTION) -> Tuple[float, float, float]:
    return (PAD_FRICTION[material], TORSIONAL_FRICTION, rolling)


def fmt(values) -> str:
    """MJCF attribute string for a tuple of numbers."""
    return " ".join(f"{v:g}" for v in values)
