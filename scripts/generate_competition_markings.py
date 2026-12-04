from pathlib import Path

OUTPUT = Path("src/shell_car_model/world/competition/markings.sdf")

# Provisional dimensions (metres)
ROAD_WIDTH = 10.0
LINE_WIDTH = 0.15
LINE_HEIGHT = 0.008

# Positions measured directly from Gazebo
MARKINGS = [
    {
        "name": "start_line",
        "x": -1.22, "y": 0.03, "z": 0.499,
        "yaw": -0.000007,
        "color": "1 0.85 0 1",
    },
    {
        "name": "stop_line_1",
        "x": -46.801, "y": 18.9796, "z": 0.4999,
        "yaw": 1.5825,
        "color": "1 0.35 0 1",
    },
    {
        "name": "stop_line_2",
        "x": -47.775, "y": 100.0880, "z": 0.4991,
        "yaw": 1.5707,
        "color": "1 0.35 0 1",
    },
    {
        "name": "stop_line_3",
        "x": -8.0109, "y": 138.642, "z": 0.5009,
        "yaw": 0.0013,
        "color": "1 0.35 0 1",
    },
    {
        "name": "finish_line",
        "x": 6.5381, "y": 139.566, "z": 0.5000,
        "yaw": 0.0026,
        "color": "1 0.85 0 1",
    },
]


def create_visual(marking):
    return f"""
      <visual name="{marking['name']}">
        <pose>
          {marking['x']} {marking['y']} {marking['z'] + 0.25}
          0 0 {marking['yaw']}
        </pose>
        <geometry>
          <box>
            <size>{LINE_WIDTH} {ROAD_WIDTH} {LINE_HEIGHT}</size>
          </box>
        </geometry>
        <material>
          <ambient>{marking['color']}</ambient>
          <diffuse>{marking['color']}</diffuse>
          <emissive>0 0 0 1</emissive>
        </material>
        <cast_shadows>false</cast_shadows>
      </visual>
"""


def main():
    visuals = "\n".join(create_visual(m) for m in MARKINGS)

    sdf = f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="competition_markings">
    <static>true</static>
    <link name="markings">
      {visuals}
    </link>
  </model>
</sdf>
"""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(sdf)

    print(f"Generated {len(MARKINGS)} markings: {OUTPUT}")
    for m in MARKINGS:
        print(f"{m['name']}: X={m['x']}, Y={m['y']}, Z={m['z']}, yaw={m['yaw']}")


if __name__ == "__main__":
    main()
