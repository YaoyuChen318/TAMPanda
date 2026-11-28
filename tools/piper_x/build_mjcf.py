"""Build piper_x.xml (arm + AgileX gripper) and copy its meshes from agilexrobotics/agx_arm_urdf.

Usage: python tools/piper_x/build_mjcf.py <agx_arm_urdf root> tampanda/environments/assets/agilex_piper_x
Then regenerate base_piper_x.xml with build_base_xml.py.
"""

import re
import shutil
import sys
from pathlib import Path

import mujoco

src, out = Path(sys.argv[1]), Path(sys.argv[2])
assets = out / "assets"
assets.mkdir(parents=True, exist_ok=True)
for stl in list((src / "piper_x/meshes").glob("*.stl")) + list((src / "agx_gripper/meshes").glob("*.stl")):
    shutil.copy(stl, assets / stl.name)

arm = (src / "piper_x/urdf/piper_x_description.urdf").read_text()
grip = (src / "piper_x/urdf/piper_x_with_gripper_description.xacro").read_text()
grip_body = grip[grip.index("<link name=\"flange_link\">"):grip.rindex("</robot>")]
# MuJoCo has no use for the virtual "gripper" joint; finger 2 is coupled to finger 1 below
grip_body = re.sub(r'<link name="gripper_link"/>\s*<joint name="gripper".*?</joint>', "", grip_body, flags=re.S)
grip_body = re.sub(r"<mimic[^>]*/>", "", grip_body)

urdf = arm[:arm.rindex("</robot>")] + grip_body + "</robot>"
urdf = re.sub(r'filename="package://[^"]*/([^/"]+)\.(stl|dae)"', r'filename="\1.stl"', urdf)
urdf = re.sub(r"(<robot[^>]*>)",
              r'\1<mujoco><compiler meshdir="assets" discardvisual="true" fusestatic="false" balanceinertia="true"/></mujoco>',
              urdf, count=1)
tmp = out / "_piper_x.urdf"
tmp.write_text(urdf)

model = mujoco.MjModel.from_xml_path(str(tmp))
raw = out / "_piper_x_raw.xml"
mujoco.mj_saveLastXML(str(raw), model)
tmp.unlink()

xml = raw.read_text()
raw.unlink()
xml = xml.replace('<mujoco model="piper_x">', '<mujoco model="piper_x">')
xml = re.sub(r'<compiler[^>]*/>', '<compiler angle="radian" meshdir="assets" autolimits="true"/>', xml)

defaults = """
  <option integrator="implicitfast"/>
  <default>
    <default class="piper_x">
      <joint damping="1" armature="0.05" frictionloss="0.1" actuatorgravcomp="true"/>
      <geom type="mesh" contype="1" conaffinity="1" rgba="0.75 0.75 0.78 1"/>
      <general dyntype="none" biastype="affine" ctrlrange="-2.618 2.618" forcerange="-60 60"/>
      <default class="finger">
        <joint damping="5" armature="0.01"/>
        <general ctrlrange="0 0.05" forcerange="-20 20" gainprm="500" biasprm="0 -500 -30"/>
      </default>
    </default>
  </default>
"""
xml = xml.replace("<asset>", defaults + "\n  <asset>", 1)

# arm and fingers use the piper_x defaults; the gripper TCP sits between the fingertips
xml = re.sub(r'<body name="base_link"', '<body name="base_link" childclass="piper_x"', xml, count=1)
xml = re.sub(r'(<body name="gripper_base"[^>]*>)',
             r'\1\n          <site name="attachment_site" pos="0 0 0.12" size="0.005" rgba="1 0 0 1" group="1"/>',
             xml, count=1)
xml = re.sub(r'(<joint name="gripper_joint[12]")', r'\1 class="finger"', xml)
# gravity compensation through the actuators, so position control has no sag
xml = re.sub(r'<body name="(link[1-6]|flange_link|gripper_base|gripper_link[12])"', r'<body name="\1" gravcomp="1"', xml)

actuators = """
  <contact>
    <exclude body1="base_link" body2="link1"/>
    <exclude body1="gripper_base" body2="gripper_link1"/>
    <exclude body1="gripper_base" body2="gripper_link2"/>
    <exclude body1="gripper_link1" body2="gripper_link2"/>
  </contact>

  <equality>
    <joint joint1="gripper_joint1" joint2="gripper_joint2" polycoef="0 -1 0 0 0" solimp="0.95 0.99 0.001" solref="0.005 1"/>
  </equality>

  <actuator>
    <general class="piper_x" name="actuator1" joint="joint1" gainprm="400" biasprm="0 -400 -40" ctrlrange="-2.618 2.618"/>
    <general class="piper_x" name="actuator2" joint="joint2" gainprm="400" biasprm="0 -400 -40" ctrlrange="0 3.1416"/>
    <general class="piper_x" name="actuator3" joint="joint3" gainprm="400" biasprm="0 -400 -40" ctrlrange="-2.967 0"/>
    <general class="piper_x" name="actuator4" joint="joint4" gainprm="100" biasprm="0 -100 -10" ctrlrange="-1.553 1.553"/>
    <general class="piper_x" name="actuator5" joint="joint5" gainprm="100" biasprm="0 -100 -10" ctrlrange="-1.553 1.553"/>
    <general class="piper_x" name="actuator6" joint="joint6" gainprm="100" biasprm="0 -100 -10" ctrlrange="-2.094 2.094"/>
    <general class="finger" name="actuator7" joint="gripper_joint1"/>
  </actuator>
"""
xml = xml.replace("</mujoco>", actuators + "</mujoco>")
(out / "piper_x.xml").write_text(xml)

print("wrote", out / "piper_x.xml")
