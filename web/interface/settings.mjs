/**
 * Reading this pack's settings from the frontend that holds them.
 */

import { app } from "../../../scripts/app.js";

/**
 * Whether an on/off setting is on.
 *
 * @param {string} id - The setting's id.
 * @param {boolean} fallback - The answer while the setting is unset or cannot be read.
 * @param {string} logName - What a failure to read it is logged under.
 * @returns {boolean} The setting, or `fallback`.
 */
export function settingOn(id, fallback, logName) {
  try {
    const value = app?.extensionManager?.setting?.get?.(id);
    if (typeof value === "boolean") return value;
    const legacy = app?.ui?.settings?.getSettingValue?.(id);
    return typeof legacy === "boolean" ? legacy : fallback;
  } catch (error) {
    console.error(`[${logName}] Failed to read ${id}:`, error);
    return fallback;
  }
}
