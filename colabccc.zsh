# Source from ~/.zshrc or ~/.bashrc to invoke `colabccc` from any working directory:
#   source /path/to/sth-colab-cyber/colabccc.zsh

if [ -n "${ZSH_VERSION:-}" ]; then
  eval '_colabccc_src=${(%):-%x}'
elif [ -n "${BASH_SOURCE[0]:-}" ]; then
  _colabccc_src="${BASH_SOURCE[0]}"
else
  _colabccc_src="$0"
fi

_COLABCCC_DIR="$(cd "$(dirname "${_colabccc_src}")" && pwd)"
unset _colabccc_src

colabccc() {
  "${_COLABCCC_DIR}/colabccc" "$@"
}
