# Raspberry Pi node setup

Host-level tweaks on the Pi nodes (pi4-kube0/1, pi5-kube0/1/2) that live
outside Kubernetes. Reapply after re-imaging a Pi.

SSH as `pi`: the Pi 4s take the `kube` key, the Pi 5s `homelab-automation`.

## net-watchdog (all Pis)

pi5-kube0's Ethernet link drops now and then (`macb ... eth0: Link is Down`).
Usually it comes back within 2 minutes, but on 2026-12-12 it stayed down
for 5 hours until a power-cycle. `net-watchdog` bounces eth0 after 2
minutes without link or gateway, and reboots after 7 minutes if the link
itself is still down or has no IP (at most once an hour). A gateway outage
with a healthy link only gets bounces, so a router reboot can't reboot
the cluster. Override settings in `/etc/default/net-watchdog`; `DRY_RUN=1`
logs without acting.

    sudo install -m755 net-watchdog /usr/local/sbin/
    sudo install -m644 net-watchdog.service /etc/systemd/system/
    sudo systemctl daemon-reload && sudo systemctl enable --now net-watchdog
    journalctl -u net-watchdog

## Raspberry Pi Connect (all Pis): off

    rpi-connect off
    systemctl --user disable --now rpi-connect.service rpi-connect-signin.path

## pi4-kube0: RTL9210 NVMe adapter

The RTL9210 USB-NVMe adapter (0bda:9210) hangs under UAS. Add to
`/boot/firmware/cmdline.txt` (once, on the single line):

    usb-storage.quirks=0bda:9210:u

`lsusb -t` should then show `Driver=usb-storage`. systemd's hardware
watchdog is also on: `RuntimeWatchdogSec=15` in `/etc/systemd/system.conf`.
