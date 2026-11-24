# Source this file. fetch_checked DIR NAME URL SHA256 puts the file NAME in DIR.
# A file that is already there must have the digest, or the call fails and leaves it alone.
# A new download goes to a temporary file in DIR and gets its new name only after its digest matches.
fetch_checked() (
  dir=$1 name=$2 url=$3 expected=$4
  if test -e "${dir}/${name}"; then
    actual=$(sha256sum "${dir}/${name}" | cut -d ' ' -f 1)
    test "${actual}" = "${expected}" || { echo "Incompatible existing file: ${dir}/${name}" >&2; exit 1; }
    exit 0
  fi
  temporary=$(mktemp "${dir}/.download.XXXXXX")
  trap 'rm -f "${temporary}"' EXIT
  curl --fail --location --output "${temporary}" "${url}" || { echo "Download failed: ${name}" >&2; exit 1; }
  actual=$(sha256sum "${temporary}" | cut -d ' ' -f 1)
  test "${actual}" = "${expected}" || { echo "Checksum mismatch: ${name}" >&2; exit 1; }
  mv -n "${temporary}" "${dir}/${name}"
)
