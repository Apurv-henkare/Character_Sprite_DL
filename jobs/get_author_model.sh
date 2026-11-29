#!/bin/bash
# Downloads the authors' published, trained MDIGAN/CollaGAN generator (TensorFlow SavedModel)
# from https://github.com/fegemo/mdigan-characters-model into ~/mdigan-characters-model.
# The big weights file (about 420 MB) is stored with Git LFS, so it comes from the "media" URL.
#
# Run on the LOGIN node (it has internet):
#     bash jobs/get_author_model.sh
set -e
DEST="$HOME/mdigan-characters-model"
RAW="https://raw.githubusercontent.com/fegemo/mdigan-characters-model/main"
MEDIA="https://media.githubusercontent.com/media/fegemo/mdigan-characters-model/main"
mkdir -p "$DEST/variables"
curl -fL -o "$DEST/saved_model.pb"         "$RAW/saved_model.pb"
curl -fL -o "$DEST/keras_metadata.pb"      "$RAW/keras_metadata.pb"
curl -fL -o "$DEST/model-description.txt"  "$RAW/model-description.txt"
curl -fL -o "$DEST/variables/variables.index" "$RAW/variables/variables.index"   # normal file (not LFS)
curl -fL -o "$DEST/variables/variables.data-00000-of-00001" "$MEDIA/variables/variables.data-00000-of-00001"
echo
ls -l "$DEST" "$DEST/variables"
echo
echo "Expected: saved_model.pb ~3.6 MB, variables.data-00000-of-00001 ~420 MB (419669913 bytes)"
