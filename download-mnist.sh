#!/usr/bin/env bash

# Download the MNIST dataset and unzip it
# Usage: ./download-mnist.sh <data-dir>
# If you don't specify a data-dir it will be stored in "data"

URLS="
https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
"
DATA_DIR="${1:-data}"

mkdir -p "$DATA_DIR"
pushd "$DATA_DIR"

# Download
for url in $URLS
do 
  curl --parallel -O "$url"
done

popd

# Unzip
gunzip -f "$DATA_DIR"/*.gz
