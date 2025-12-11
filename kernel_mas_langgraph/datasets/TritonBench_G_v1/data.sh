#!/bin/bash

cd $(dirname ${BASH_SOURCE[0]})

for file in ./*.py; do

    filename=$(basename "$file")
    file_name=${filename%.py}

    mkdir $file_name
    mv $file $file_name


done