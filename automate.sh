#!/bin/bash

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config-epochs-file>"
    exit 1
fi

CONFIG_EPOCHS_FILE=$1

while IFS=' ' read -r config_path epoch_num tag || [[ -n "$config_path" ]]; do
    # Skip empty lines
    if [ -z "$config_path" ]; then
        continue
    fi

    if [ -z "$tag" ]; then
        tag="default"
    fi

    config_name=$(basename $config_path .py)

    pth_file="work_dirs/${config_name}/epoch_${epoch_num}_ema.pth"
    output_file="work_dirs/${config_name}/results_${tag}_${epoch_num}_epochs_ema_.txt"

    # Running the test command
    python tools/test.py $config_path $pth_file --eval mAP --offline-test > $output_file

    echo "Test completed for ${config_name}, epoch ${epoch_num} with tag '${tag}'. Results saved to ${output_file}."
done < "$CONFIG_EPOCHS_FILE"

echo "All tests completed."
