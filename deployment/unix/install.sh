#!/bin/bash
# The Linux and macOS installer of μSAM2. 'build.py' appends the payload, a tar.gz archive, after the last line.
# Options: --cpu (do not use the GPU), --prefix <folder>, --uninstall
set -u -o pipefail
# The tools of an active conda environment can behave differently, e.g. its 'gio' cannot mark the icon as trusted.
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

fail() {
    echo
    echo "Error: $1" >&2
    [ -f "$root/install.log" ] && echo "The details are in the file $root/install.log" >&2
    exit 1
}

setting() { sed -n "s/^$1=//p" "$root/settings.txt"; }

has_nvidia_gpu() {
    # The PyTorch builds of conda-forge do not support the GPUs of the NVIDIA Jetson boards.
    [ -f /etc/nv_tegra_release ] && return 1
    command -v nvidia-smi > /dev/null || return 1
    local cuda
    # The table header contains the newest CUDA version that the driver supports.
    cuda=$(nvidia-smi 2> /dev/null | sed -nE 's/.*CUDA[^:|]*Version *: *([0-9]+).*/\1/p' | head -n 1)
    [ -n "$cuda" ] && [ "$cuda" -ge 12 ]
}

detect_platform() {
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64) platform=linux-64 ;;
        Linux-aarch64 | Linux-arm64) platform=linux-aarch64 ;;
        Darwin-arm64) platform=osx-arm64 ;;
        Darwin-x86_64)
            platform=osx-64
            # A terminal that runs with Rosetta reports the wrong processor.
            [ "$(sysctl -n sysctl.proc_translated 2> /dev/null)" = "1" ] && platform=osx-arm64
            ;;
        *) fail "μSAM2 does not support this system: $(uname -s) $(uname -m)." ;;
    esac
}

check_disk_space() {
    local needed=7 free
    [ "$environment" = "gpu" ] && needed=18
    # An update needs less space. pip creates this command once the environment is complete.
    [ -f "$root/.pixi/envs/$environment/bin/micro_sam" ] && needed=$((needed / 2))
    free=$(df -Pk "$root" | awk 'NR == 2 { print int($4 / 1000000) }')
    [ "$free" -ge "$needed" ] && return
    rmdir "$root" 2> /dev/null
    fail "μSAM2 needs $needed GB of free disk space, but only $free GB are free in $root.
Use the option '--prefix <folder>' to install it on another disk."
}

sha256() {
    if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

download_pixi() {
    local archive="$root/tools/pixi.tar.gz" url hash attempt
    url=$(setting "pixi_url_$platform")
    hash=$(setting "pixi_sha256_$platform")
    mkdir -p "$root/tools"
    for attempt in 1 2 3; do
        [ -f "$archive" ] && [ "$(sha256 "$archive")" = "$hash" ] && break
        if command -v curl > /dev/null; then
            curl -fsSL -o "$archive" "$url" 2>> "$root/install.log" || sleep $((attempt * 2))
        elif command -v wget > /dev/null; then
            wget -nv -O "$archive" "$url" 2>> "$root/install.log" || sleep $((attempt * 2))
        else
            fail "The installation needs 'curl' or 'wget'. Please install one of them and try again."
        fi
    done
    [ -f "$archive" ] && [ "$(sha256 "$archive")" = "$hash" ] || fail "The download failed. Check your internet connection."
    tar -xzf "$archive" -C "$root/tools" || fail "Could not unpack the package manager."
}

# pixi unpacks a package in a temporary folder and renames it when the package is complete.
count_packages() { find "$root/cache/pkgs" -mindepth 1 -maxdepth 1 -type d ! -name '.*' 2> /dev/null | wc -l; }

# The download size of an environment in GB.
download_size() {
    LC_ALL=C awk -v name="$1_$platform" '$1 == name { sum += $3 } END { printf "%.1f", sum / 1e9 }' "$root/packages.txt"
}

run_pixi() {
    # '-q' hides the warning about post-link scripts, which users should ignore. It keeps the progress and the errors.
    PIXI_HOME="$root/tools" PIXI_CACHE_DIR="$root/cache" RATTLER_CACHE_DIR="$root/cache" "$root/tools/pixi" install \
        -q --frozen --no-config --environment "$1" --manifest-path "$root/pixi.toml"
}

install_environment() {
    local attempt=0 before after
    echo "Step 1 of 3: Download ($(download_size "$1") GB)"
    before=$(count_packages)
    while [ "$attempt" -lt 3 ]; do
        if [ "$attempt" -lt 2 ]; then
            run_pixi "$1" >> "$root/install.log" && return 0
        else
            # pixi only shows the progress in a terminal, so only the last attempt writes the errors to the log.
            run_pixi "$1" 2>&1 | tee -a "$root/install.log" && return 0
        fi
        # The next attempt continues with the packages that are finished.
        after=$(count_packages)
        if [ "$after" -gt "$before" ]; then attempt=1; else attempt=$((attempt + 1)); fi
        before=$after
        sleep $((attempt * 2))
    done
    return 1
}

create_linux_icon() {
    local applications="${XDG_DATA_HOME:-$HOME/.local/share}/applications" desktop
    mkdir -p "$applications"
    cat > "$applications/uSAM2.desktop" << END
[Desktop Entry]
Type=Application
Name=μSAM2
Comment=Segment Anything for Microscopy
Exec="$python" -I -X utf8 "$root/usam2_launcher.py"
Icon=$root/logo.png
Terminal=false
Categories=Science;Biology;
Keywords=usam;usam2;microsam;micro-sam;segment anything;
END
    chmod +x "$applications/uSAM2.desktop"
    desktop=$(xdg-user-dir DESKTOP 2> /dev/null || echo "$HOME/Desktop")
    if [ -d "$desktop" ] && [ "$desktop" != "$HOME" ]; then
        cp "$applications/uSAM2.desktop" "$desktop/uSAM2.desktop"
        chmod +x "$desktop/uSAM2.desktop"
        # GNOME only starts desktop icons that are marked as trusted.
        gio set "$desktop/uSAM2.desktop" metadata::trusted true 2> /dev/null
    fi
    return 0
}

create_mac_app() {
    local app="$HOME/Applications/μSAM2.app" iconset="$root/logo.iconset" size
    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$iconset"
    for size in 16 32 128 256 512; do
        sips -z $size $size "$root/logo_square.png" --out "$iconset/icon_${size}x${size}.png" > /dev/null
    done
    iconutil -c icns "$iconset" -o "$app/Contents/Resources/logo.icns"
    rm -rf "$iconset"
    cat > "$app/Contents/Info.plist" << END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>μSAM2</string>
    <key>CFBundleIdentifier</key><string>io.github.computational-cell-analytics.usam2</string>
    <key>CFBundleVersion</key><string>$(setting version)</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleExecutable</key><string>uSAM2</string>
    <key>CFBundleIconFile</key><string>logo</string>
    <key>NSHighResolutionCapable</key><true/>
    <!-- Without this, macOS starts an app that is a script with Rosetta. -->
    <key>LSArchitecturePriority</key><array><string>arm64</string><string>x86_64</string></array>
</dict>
</plist>
END
    printf '#!/bin/bash\nexec "%s" -I -X utf8 "%s"\n' "$python" "$root/usam2_launcher.py" > "$app/Contents/MacOS/uSAM2"
    chmod +x "$app/Contents/MacOS/uSAM2"
    ln -sfn "$app" "$HOME/Desktop/μSAM2"
}

uninstall() {
    [ -f "$root/usam2_launcher.py" ] || fail "μSAM2 is not installed in $root."
    # Only delete what the installer created, in case the folder contains other files.
    rm -rf "$root/.pixi" "$root/cache" "$root/tools"
    rm -f "$root"/micro_sam-*.whl "$root"/{install.log,logo.ico,logo.png,logo_square.png,pixi.lock,pixi.toml}
    rm -f "$root"/{packages.txt,settings.txt,uSAM2.log,usam2_launcher.py,usam2_splash.py,hippo.json}
    rmdir "$root" 2> /dev/null
    if [ "$(uname -s)" = "Darwin" ]; then
        rm -rf "$HOME/Applications/μSAM2.app"
        rm -f "$HOME/Desktop/μSAM2"
    else
        rm -f "${XDG_DATA_HOME:-$HOME/.local/share}/applications/uSAM2.desktop"
        rm -f "$(xdg-user-dir DESKTOP 2> /dev/null || echo "$HOME/Desktop")/uSAM2.desktop"
    fi
    echo "μSAM2 was removed."
}

main() {
    local use_gpu=true remove=false payload_line
    if [ "$(uname -s)" = "Darwin" ]; then
        root="$HOME/Library/uSAM2"
    else
        root="${XDG_DATA_HOME:-$HOME/.local/share}/uSAM2"
    fi
    while [ $# -gt 0 ]; do
        case "$1" in
            --cpu) use_gpu=false ;;
            --prefix) [ -n "${2:-}" ] || fail "The option --prefix needs a folder."; root="$2"; shift ;;
            --uninstall) remove=true ;;
            *) fail "Unknown option: $1" ;;
        esac
        shift
    done
    [ "$(id -u)" -ne 0 ] || [ -n "${USAM2_ALLOW_ROOT:-}" ] || fail "Please run this installer without 'sudo'."
    if $remove; then uninstall; exit 0; fi

    detect_platform
    environment=default
    if $use_gpu && [[ $platform == linux-* ]] && has_nvidia_gpu; then environment=gpu; fi
    echo "Installing μSAM2 in $root"
    [ "$environment" = "gpu" ] && echo "An NVIDIA GPU was found and will be used."

    mkdir -p "$root" || exit 1
    root=$(cd "$root" && pwd)
    if pgrep -f "$root/usam2_launcher.py" > /dev/null; then fail "μSAM2 is running. Please close it and try again."; fi
    check_disk_space
    : > "$root/install.log"
    # Settings of other python installations must not change this one.
    unset PYTHONPATH PYTHONHOME CONDA_PREFIX QT_PLUGIN_PATH

    rm -f "$root"/micro_sam-*.whl
    payload_line=$(awk '/^__PAYLOAD__$/ { print NR + 1; exit }' "$0")
    tail -n +"$payload_line" "$0" | tar -xzf - -C "$root" || fail "This file is damaged. Please download it again."
    download_pixi

    if [ "$environment" = "gpu" ] && ! install_environment gpu; then
        echo "The version for NVIDIA GPUs could not be installed, continue with the CPU version."
        environment=default
    fi
    if [ "$environment" = "default" ]; then
        install_environment default || fail "The download failed. Check your internet connection and try again."
    fi

    echo "Step 2 of 3: Install"
    python="$root/.pixi/envs/$environment/bin/python"
    "$python" -I -m pip install --isolated --no-deps --no-index --force-reinstall --disable-pip-version-check \
        "$root/$(setting wheel)" >> "$root/install.log" 2>&1 || fail "micro-sam could not be installed."
    echo "Step 3 of 3: Check (this can take a few minutes)"
    "$python" -I -X utf8 "$root/usam2_launcher.py" --check >> "$root/install.log" 2>&1 || fail "μSAM2 was installed, but it does not start."
    tail -n 1 "$root/install.log"

    if [ "$(uname -s)" = "Darwin" ]; then create_mac_app; else create_linux_icon; fi
    if [ "$environment" = "gpu" ]; then rm -rf "$root/.pixi/envs/default"; else rm -rf "$root/.pixi/envs/gpu"; fi
    rm -rf "$root/cache"
    echo
    echo "μSAM2 is installed. Start it from your desktop or your applications."
}

main "$@"
exit 0
# shellcheck disable=SC2317
__PAYLOAD__
