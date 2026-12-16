/**
 * Text put on the system clipboard from a panel.
 */

/**
 * Copy one text to the clipboard.
 *
 * @param {string} text - The text to copy.
 * @returns {Promise<boolean>} True when the clipboard took it.
 */
export async function copyText(text) {
  const said = typeof text === "string" ? text : String(text ?? "");
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(said);
      return true;
    }
  } catch (error) {
    console.warn("[WASNodeSuite.Clipboard] The clipboard refused the text, trying the page's own copy:", error);
  }
  // The page's own copy command, for a page with no clipboard API.
  const field = document.createElement("textarea");
  field.value = said;
  field.setAttribute("readonly", "");
  field.style.cssText = "position:fixed;left:-9999px;top:0;opacity:0";
  document.body.appendChild(field);
  try {
    field.select();
    return document.execCommand("copy");
  } catch (error) {
    console.error("[WASNodeSuite.Clipboard] Failed to copy the text:", error);
    return false;
  } finally {
    field.remove();
  }
}
