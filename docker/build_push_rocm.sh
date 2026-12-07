#!/bin/bash
# Build and push the Tiberius image for AMD GPUs (ROCm) from the checked-out
# source tree. Run on a machine with Docker and `docker login` done. The
# NVIDIA image is built with docker/build_push.sh.
#
#   docker/build_push_rocm.sh            # main: tags <version>-amd and amd
#                                        # any other branch: tags dev-amd
#   TAG=dev-amd docker/build_push_rocm.sh    # explicit tag; only the release
#                                        # tag (<pyproject version>-amd) also moves amd
#   PUSH=0 docker/build_push_rocm.sh     # build only
#   IMAGE=myuser/tiberius docker/build_push_rocm.sh   # other Docker Hub repo
#   DOCKER="sudo docker" docker/build_push_rocm.sh
#
# For another ROCm line, set BASE_IMAGE, TF_ROCM_WHEEL and TF_ROCM_INDEX
# (see the top of docker/Dockerfile.rocm); they are passed on as build args.
# Give such a build its own TAG so it does not replace the default image.
#
# Refuses to build from a dirty working tree so the image always matches a
# commit; set ALLOW_DIRTY=1 to override for a local test build.
#
# The README tells AMD users to pull :amd. The tags carry a suffix (-amd), so
# the version check of `tiberius.py --singularity`, which only reads bare
# semver tags, ignores them. :dev-amd is the image of a branch under
# development and never moves :amd.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

DOCKER=${DOCKER:-docker}
IMAGE=${IMAGE:-gaiusaugustus/tiberius}
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)
RELEASE_TAG="$VERSION-amd"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ -z "${TAG:-}" ]; then
    if [ "$BRANCH" = main ]; then TAG=$RELEASE_TAG; else TAG=dev-amd; fi
fi
PUSH=${PUSH:-1}
COMMIT=$(git rev-parse HEAD)

# The release tag also moves :amd; every other tag (dev-amd, test builds) does not.
TAGS=("$TAG")
if [ "$TAG" = "$RELEASE_TAG" ]; then
    TAGS+=(amd)
fi
TAG_ARGS=()
for t in "${TAGS[@]}"; do
    TAG_ARGS+=(-t "$IMAGE:$t")
done

# Optional overrides of the ROCm base image and TensorFlow wheel.
BUILD_ARGS=(--build-arg TIBERIUS_GIT_COMMIT="$COMMIT")
for v in BASE_IMAGE TF_ROCM_WHEEL TF_ROCM_INDEX; do
    if [ -n "${!v:-}" ]; then
        BUILD_ARGS+=(--build-arg "$v=${!v}")
    fi
done

# Everything the Dockerfile copies into the image (see .dockerignore) plus
# the build files themselves.
IMAGE_INPUTS="tiberius tiberius.py model_cfg pyproject.toml README.md LICENSE docker .dockerignore"
# shellcheck disable=SC2086  # IMAGE_INPUTS is a word list on purpose
if [ -n "$(git status --porcelain -- $IMAGE_INPUTS)" ] \
        && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
    echo "Working tree has uncommitted changes in files that go into the image." >&2
    echo "Commit them first, or set ALLOW_DIRTY=1 for a throwaway test build." >&2
    exit 1
fi

echo "[$(date)] Building $IMAGE:{$(IFS=,; echo "${TAGS[*]}")} from $BRANCH@${COMMIT:0:7}"
$DOCKER build -f docker/Dockerfile.rocm \
    "${BUILD_ARGS[@]}" \
    "${TAG_ARGS[@]}" .

if [ "$PUSH" = 1 ]; then
    for t in "${TAGS[@]}"; do
        echo "[$(date)] Pushing $IMAGE:$t"
        $DOCKER push "$IMAGE:$t"
    done
fi

echo "[$(date)] Done."
echo ""
echo "Pull with:"
echo "  singularity build tiberius_amd.sif docker://$IMAGE:$TAG"
