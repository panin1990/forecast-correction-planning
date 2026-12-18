#!/bin/bash
set -eu
P=$PWD/../../../.pilot-env/bin/python
work=$(mktemp -d "$PWD/baseline-copy.XXXXXXXX")
echo "$work"
git archive exploratory-v1 | tar xf - -C "$work"
cp sadl_lewm_tworoom_s3072/*.pt "$work/sadl_lewm_tworoom_s3072/"
cd "$work"
export PYTHONPATH=.:final
shasum -a 256 -c final/SHA256.lock final/sfa.sha256
for task in run_final oracle 'measure old fresh' 'verify old fresh' geometry factor check_factor recheck probe slow_error report; do
 set -- $task; script=$1; shift; "$P" final/"$script".py "$@"
done
