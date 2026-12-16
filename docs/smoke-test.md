# Smoke test

Before the label farm spends its full budget (about 25,500 container-hours, about $663 at spot for 17,745 patches in
`docs/cost.md`), `src/smoke.py` relabels ten pilot instances with known labels on one AWS machine.

## What the test answers

The run checks three things before scaling out: whether a cloud machine produces the same labels as the pilot, how fast
native x86 runs compared with the pilot's Rosetta timings on an Apple M3, and how many containers one machine runs
before they contend.

## The machine and its hard stop

The launch creates one `c7a.4xlarge` (16 vCPUs, 32 GiB) as a one-time spot instance in `us-west-2`, running Ubuntu
24.04 from the SSM public parameter with a 200 GB `gp3` disk deleted on termination. Both the instance and its disk
carry the tag `project=agent-patch-features-smoke`, and SSH is open only to the caller's public IP address.

The startup script installs Docker, k3s on Docker (so pods see the images Docker pulls), and `uv`. As its first action,
the script schedules `shutdown -h +180`, and the launch sets shutdown behavior to terminate, destroying the machine and
its disk within three hours regardless of outcome. That self-termination serves as the hard stop because an AWS budget
only sends alerts.

## The ten instances

`SMOKE` in `src/smoke.py` selects ten pilot instances: the cheapest instance in each of seven repositories with a patch
the pilot labeled correct (`requests`, `pytest`, `Sphinx`, `astropy`, `xarray`, `scikit-learn`, and `matplotlib`), plus
three patches the pilot labeled wrong (`django__django-11149`, `django__django-7530`, and `sympy__sympy-13551`).
Including three wrong patches ensures the run fails if the farm mislabels.

In the pilot's timings, those ten instances take about 11 container-hours. At 14 parallel containers, the smoke test
takes about 1.5 hours of wall time because SymPy's one-hour test timeout sets the floor.

## Cost

Spot pricing for `c7a.4xlarge` ranged from about $0.29 to $0.42 an hour in the price aggregators checked, so a
three-hour cap limits compute to at most about $1.30 plus under $0.10 for disk. The AWS budget is set to $20 a month
with email alerts at 50% and 100%.

## Steps

Every AWS step in `src/smoke.py` prints its planned command and makes changes only when `--execute` is passed, so check
each step without `--execute` first.

1. Configure the AWS CLI once in region `us-west-2` and verify credentials:

   ```sh
   aws configure sso
   aws sts get-caller-identity
   ```

2. Create the monthly budget alert, first as a dry run and then with `--execute`:

   ```sh
   PYTHONPATH=src uv run python src/smoke.py budget --email ADDRESS
   PYTHONPATH=src uv run python src/smoke.py budget --email ADDRESS --execute
   ```

3. Launch the spot instance, first as a dry run and then with `--execute`. The command looks up the Ubuntu image,
   imports `~/.ssh/id_ed25519.pub` as a key pair, creates the security group with SSH restricted to the caller's public
   IP address, and prints the `run-instances` result:

   ```sh
   PYTHONPATH=src uv run python src/smoke.py launch
   PYTHONPATH=src uv run python src/smoke.py launch --execute
   ```

   Fetch the running instance's public IP address:

   ```sh
   aws --region us-west-2 ec2 describe-instances --filters Name=tag:project,Values=agent-patch-features-smoke Name=instance-state-name,Values=running --query 'Reservations[].Instances[].PublicIpAddress' --output text
   ```

4. Wait for the startup script to finish installing Docker, k3s, and `uv`:

   ```sh
   ssh ubuntu@IP cloud-init status --wait
   ```

5. Copy the code and its two inputs to the machine:

   ```sh
   rsync -az --exclude data --exclude .venv ./ ubuntu@IP:agent-patch-features/
   rsync -az --relative data/raw/verified data/derived/patches ubuntu@IP:agent-patch-features/
   ```

6. Sync dependencies and run the labeler at 14 parallel containers on the machine:

   ```sh
   ssh ubuntu@IP 'cd agent-patch-features && ~/.local/bin/uv sync --locked && KUBECONFIG=/etc/rancher/k3s/k3s.yaml PYTHONPATH=src ~/.local/bin/uv run python src/smoke.py label --parallel 14'
   ```

7. Copy the runs back to the local machine:

   ```sh
   rsync -az ubuntu@IP:agent-patch-features/data/runs/ data/smoke/runs/
   ```

8. Compare the smoke-test labels against the pilot. The command prints the labels found, how many agree with the pilot,
   any that disagree or are missing, and `native_over_rosetta` (native test seconds over the pilot's):

   ```sh
   PYTHONPATH=src uv run python src/smoke.py compare
   ```

9. Tear down the AWS resources, first as a dry run and then with `--execute`. The teardown terminates the tagged
   instance and waits, removes the security group and key pair, and queries for any remaining tagged instance or disk.
   That final listing must print nothing:

   ```sh
   PYTHONPATH=src uv run python src/smoke.py teardown
   PYTHONPATH=src uv run python src/smoke.py teardown --execute
   ```

## Pass condition

The smoke test passes when all ten labels agree with the pilot's and no label is missing. Once it passes,
`native_over_rosetta` multiplies the farm's container-hours in `docs/cost.md`, and the full run's machine count and
budget are chosen from that repriced total. Investigate any disagreement before scaling out because it indicates the
farm labels differently from the pilot.

## When a step fails

If any step fails, the scheduled shutdown still terminates the machine and deletes its disk within three hours. Run the
teardown step anyway because it also removes the security group and key pair and confirms that no tagged instance or
disk remains.
