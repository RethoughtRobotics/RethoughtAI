# shellcheck shell=bash
# Sourced by scripts/run_inference, start, stop and home: ROS, the Baxter messages, the robot's middleware,
# ENGAGE, the runtime's engage service, and HOME_TOPIC, the teleop's home button the runtime also
# listens to (config: $CONFIG, default configs/baxter.yaml).
set +u
source /opt/ros/kilted/setup.bash
source "${BAXTER_WS:-$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../baxter_sdk")}/install/setup.bash"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_zenoh_cpp}"
# shellcheck disable=SC2034  # read by the scripts that source this file
read -r ENGAGE HOME_TOPIC HOME_TOPIC_OTHER < <(python3 -c "import os,sys,yaml; c=yaml.safe_load(open(sys.argv[1]))['inference']; arm=os.environ.get('ARM') or c.get('arm','both'); e=c['engage'] if arm==c.get('arm') and 'engage' in c else f'/policy/{arm}/engage'; a=c.get('arms',{}); h=list(dict.fromkeys(v['home'] for v in a.values())) if arm=='both' else [a[arm]['home'] if arm in a and 'home' in a[arm] else c['home']]; print(e,*h)" \
    "${CONFIG:-$(dirname "${BASH_SOURCE[0]}")/../configs/baxter.yaml}")
