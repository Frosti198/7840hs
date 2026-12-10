// SPDX-License-Identifier: GPL-2.0-only
/*
 * phoenix_smu_pmf - Native Linux platform_profile driver for AMD Phoenix (7840HS)
 * laptops without ACPI AMDI0102 PMF support (e.g. Mechrevo Wujie 14).
 *
 * Bridges Linux power-profiles-daemon (/sys/class/platform-profile/) directly
 * to the Phoenix Point MP1 SMU via kernel amd_smn_read/amd_smn_write.
 */

#define pr_fmt(fmt) KBUILD_MODNAME ": " fmt

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <linux/mutex.h>
#include <linux/delay.h>
#include <linux/platform_device.h>
#include <linux/platform_profile.h>
#include <asm/cpu_device_id.h>
#include <asm/processor.h>
#include <asm/amd/node.h>

/* Phoenix Point (Family 19h, Model 74h) MP1 SMU mailbox registers */
#define MP1_C2PMSG_MESSAGE_ADDR   0x03B10528U
#define MP1_C2PMSG_RESPONSE_ADDR  0x03B10578U
#define MP1_C2PMSG_ARG_BASE       0x03B10998U

/* SMU response codes */
#define SMU_REP_OK                0x01U

/* Phoenix Point MP1 SMU message IDs */
#define SMU_MSG_TEST              0x01U
#define SMU_MSG_SET_STAPM_LIMIT   0x14U
#define SMU_MSG_SET_FAST_LIMIT    0x15U
#define SMU_MSG_SET_SLOW_LIMIT    0x16U
#define SMU_MSG_SET_TCTL_TEMP     0x19U

#define SMU_TIMEOUT_US            50000U
#define SMU_POLL_US               50U

struct phoenix_power_profile {
	const char *label;
	u32 stapm_mw;
	u32 fast_mw;
	u32 slow_mw;
	u32 tctl_c;
};

static const struct phoenix_power_profile profile_low_power = {
	.label    = "low-power",
	.stapm_mw = 20000,
	.fast_mw  = 25000,
	.slow_mw  = 20000,
	.tctl_c   = 80,
};

static const struct phoenix_power_profile profile_balanced = {
	.label    = "balanced",
	.stapm_mw = 35000,
	.fast_mw  = 42000,
	.slow_mw  = 35000,
	.tctl_c   = 85,
};

static const struct phoenix_power_profile profile_performance = {
	.label    = "performance",
	.stapm_mw = 54000,
	.fast_mw  = 60000,
	.slow_mw  = 54000,
	.tctl_c   = 90,
};

struct phoenix_smu_data {
	struct mutex lock;
	struct platform_device *pdev;
	struct device *ppdev;
	enum platform_profile_option current_profile;
};

static struct phoenix_smu_data *g_smu;

static int phoenix_smu_send_msg(struct phoenix_smu_data *data, u32 msg, u32 arg0)
{
	u32 rep = 0;
	int ret, i;
	unsigned int elapsed = 0;

	mutex_lock(&data->lock);

	/* Clear previous response */
	ret = amd_smn_write(0, MP1_C2PMSG_RESPONSE_ADDR, 0);
	if (ret)
		goto out;

	/* Write ARG0..ARG5 */
	ret = amd_smn_write(0, MP1_C2PMSG_ARG_BASE, arg0);
	if (ret)
		goto out;
	for (i = 1; i < 6; i++) {
		ret = amd_smn_write(0, MP1_C2PMSG_ARG_BASE + (i * 4), 0);
		if (ret)
			goto out;
	}

	/* Trigger SMU message */
	ret = amd_smn_write(0, MP1_C2PMSG_MESSAGE_ADDR, msg);
	if (ret)
		goto out;

	/* Poll for non-zero response */
	while (elapsed < SMU_TIMEOUT_US) {
		ret = amd_smn_read(0, MP1_C2PMSG_RESPONSE_ADDR, &rep);
		if (ret)
			goto out;
		if (rep != 0)
			break;
		udelay(SMU_POLL_US);
		elapsed += SMU_POLL_US;
	}

	if (rep == 0) {
		pr_err("SMU timeout on msg 0x%02x (arg=%u)\n", msg, arg0);
		ret = -ETIMEDOUT;
	} else if (rep != SMU_REP_OK) {
		pr_err("SMU rejected msg 0x%02x (arg=%u), response=0x%02x\n",
		       msg, arg0, rep);
		ret = -EIO;
	} else {
		ret = 0;
	}

out:
	mutex_unlock(&data->lock);
	return ret;
}

static int phoenix_apply_profile(struct phoenix_smu_data *data,
				 const struct phoenix_power_profile *p)
{
	int ret;

	ret = phoenix_smu_send_msg(data, SMU_MSG_SET_STAPM_LIMIT, p->stapm_mw);
	if (ret)
		return ret;
	ret = phoenix_smu_send_msg(data, SMU_MSG_SET_FAST_LIMIT, p->fast_mw);
	if (ret)
		return ret;
	ret = phoenix_smu_send_msg(data, SMU_MSG_SET_SLOW_LIMIT, p->slow_mw);
	if (ret)
		return ret;
	ret = phoenix_smu_send_msg(data, SMU_MSG_SET_TCTL_TEMP, p->tctl_c);
	if (ret)
		return ret;

	pr_info("Applied profile '%s': STAPM=%uW, Fast=%uW, Slow=%uW, Tctl=%uC\n",
		p->label, p->stapm_mw / 1000, p->fast_mw / 1000,
		p->slow_mw / 1000, p->tctl_c);
	return 0;
}

static int phoenix_pp_probe(void *drvdata, unsigned long *choices)
{
	set_bit(PLATFORM_PROFILE_LOW_POWER, choices);
	set_bit(PLATFORM_PROFILE_BALANCED, choices);
	set_bit(PLATFORM_PROFILE_PERFORMANCE, choices);
	return 0;
}

static int phoenix_pp_get(struct device *dev,
			  enum platform_profile_option *profile)
{
	struct phoenix_smu_data *data = dev_get_drvdata(dev);

	*profile = data->current_profile;
	return 0;
}

static int phoenix_pp_set(struct device *dev,
			  enum platform_profile_option profile)
{
	struct phoenix_smu_data *data = dev_get_drvdata(dev);
	const struct phoenix_power_profile *target;
	int ret;

	switch (profile) {
	case PLATFORM_PROFILE_LOW_POWER:
		target = &profile_low_power;
		break;
	case PLATFORM_PROFILE_BALANCED:
		target = &profile_balanced;
		break;
	case PLATFORM_PROFILE_PERFORMANCE:
		target = &profile_performance;
		break;
	default:
		return -EOPNOTSUPP;
	}

	ret = phoenix_apply_profile(data, target);
	if (ret)
		return ret;

	data->current_profile = profile;
	return 0;
}

static const struct platform_profile_ops phoenix_pp_ops = {
	.probe       = phoenix_pp_probe,
	.profile_get = phoenix_pp_get,
	.profile_set = phoenix_pp_set,
};

static int __init phoenix_smu_pmf_init(void)
{
	int ret;

	/* Safety check: only load on AMD Family 19h, Model 74h/75h (Phoenix/Hawk Point) */
	if (boot_cpu_data.x86_vendor != X86_VENDOR_AMD ||
	    boot_cpu_data.x86 != 0x19 ||
	    (boot_cpu_data.x86_model != 0x74 && boot_cpu_data.x86_model != 0x75)) {
		pr_err("Unsupported CPU (vendor=%u family=0x%x model=0x%x)\n",
		       boot_cpu_data.x86_vendor, boot_cpu_data.x86,
		       boot_cpu_data.x86_model);
		return -ENODEV;
	}

	g_smu = kzalloc(sizeof(*g_smu), GFP_KERNEL);
	if (!g_smu)
		return -ENOMEM;

	mutex_init(&g_smu->lock);
	g_smu->current_profile = PLATFORM_PROFILE_BALANCED;

	/* Verify SMU responds to TestMessage before registering platform_profile */
	ret = phoenix_smu_send_msg(g_smu, SMU_MSG_TEST, 0);
	if (ret) {
		pr_err("Phoenix MP1 SMU did not respond to TestMessage (%d)\n", ret);
		kfree(g_smu);
		g_smu = NULL;
		return ret;
	}

	g_smu->pdev = platform_device_register_simple("phoenix-smu-pmf", -1, NULL, 0);
	if (IS_ERR(g_smu->pdev)) {
		ret = PTR_ERR(g_smu->pdev);
		kfree(g_smu);
		g_smu = NULL;
		return ret;
	}

	g_smu->ppdev = platform_profile_register(&g_smu->pdev->dev,
						 "phoenix-smu-pmf",
						 g_smu,
						 &phoenix_pp_ops);
	if (IS_ERR(g_smu->ppdev)) {
		ret = PTR_ERR(g_smu->ppdev);
		platform_device_unregister(g_smu->pdev);
		kfree(g_smu);
		g_smu = NULL;
		return ret;
	}

	pr_info("Loaded successfully for AMD Phoenix (family 0x%x model 0x%x)\n",
		boot_cpu_data.x86, boot_cpu_data.x86_model);
	return 0;
}

static void __exit phoenix_smu_pmf_exit(void)
{
	if (!g_smu)
		return;

	platform_profile_remove(g_smu->ppdev);
	platform_device_unregister(g_smu->pdev);
	kfree(g_smu);
	g_smu = NULL;
	pr_info("Unloaded\n");
}

module_init(phoenix_smu_pmf_init);
module_exit(phoenix_smu_pmf_exit);

MODULE_AUTHOR("erolox / Antigravity");
MODULE_DESCRIPTION("Native platform_profile driver for AMD Phoenix MP1 SMU");
MODULE_LICENSE("GPL");
