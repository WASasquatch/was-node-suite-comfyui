/**
 * H3 Sparse Attention: the kernel choice greyed under every method but spark-attn.
 */

import { chainWidgetCallback } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.H3SparseAttention";
const NODE_IDS = new Set(["WASH3SparseAttention"]);

// The method whose kernel the kernel widget picks.
const KERNEL_METHOD = "spark-attn";

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_IDS.has(nodeData?.name)) return;
    const proto = nodeType.prototype;
    if (proto.__was_h3_sparse_attention_wrapped) return;
    proto.__was_h3_sparse_attention_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const widget = (name) => (this.widgets ?? []).find((each) => each?.name === name);
        const dim = () => {
          const kernel = widget("kernel");
          if (kernel) kernel.disabled = widget("method")?.value !== KERNEL_METHOD;
          this.setDirtyCanvas?.(true, true);
        };
        chainWidgetCallback(this, "method", dim, EXT_NAME);
        dim();

        const originalOnConfigure = this.onConfigure;
        this.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          dim();
          return configured;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to grey the kernel choice:`, error);
      }
      return result;
    };
  },
});
