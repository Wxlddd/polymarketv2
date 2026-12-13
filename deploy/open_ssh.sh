#!/bin/bash
# Run in Azure Cloud Shell: key-only SSH + fail2ban on the VM, then open TCP 22 in its NSG.
# The port is opened only if the VM confirms password login is off.
set +H
az account set --subscription "Azure for Students"
RG=BOSTON-PAPER; VM=boston-paper-vm

OUT=$(az vm run-command invoke -g $RG -n $VM --command-id RunShellScript --query "value[0].message" -o tsv --scripts '
printf "PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin no\nPubkeyAuthentication yes\nAllowUsers azureuser\n" > /etc/ssh/sshd_config.d/00-hardening.conf
mkdir -p /run/sshd
sshd -t && systemctl try-reload-or-restart ssh
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fail2ban >/dev/null 2>&1; systemctl enable --now fail2ban
sshd -T | grep -E "^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin|pubkeyauthentication) "
echo "fail2ban: $(systemctl is-active fail2ban)"')
echo "$OUT"
echo "$OUT" | grep -q "^passwordauthentication no" || { echo "STOP: password login still on, port NOT opened"; exit 1; }

NIC=$(az vm show -g $RG -n $VM --query "networkProfile.networkInterfaces[0].id" -o tsv)
NSG=$(az network nic show --ids "$NIC" --query "networkSecurityGroup.id" -o tsv)
[ -n "$NSG" ] || { echo "STOP: no NSG on the NIC"; exit 1; }
az network nsg rule create -g "$(echo "$NSG" | cut -d/ -f5)" --nsg-name "$(basename "$NSG")" -n AllowSSH-keyonly \
  --priority 1010 --direction Inbound --access Allow --protocol Tcp --destination-port-ranges 22 \
  --source-address-prefixes Internet --query "{rule:name, access:access, port:destinationPortRange}" -o table
echo "public IP: $(az vm list-ip-addresses -g $RG -n $VM --query "[0].virtualMachine.network.publicIpAddresses[0].ipAddress" -o tsv)"
