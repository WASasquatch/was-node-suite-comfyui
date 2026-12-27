/**
 * Skins that hold eight bones a corner, where Three.js reads four.
 *
 * A glTF model keeps the fifth to eighth bone in `JOINTS_1` and `WEIGHTS_1`, which its loader leaves on the geometry unread.
 */

import * as THREE from "../vendor/three/three.module.mjs";

// The names the loader files the second four bones under.
const MORE_JOINTS = "joints_1";
const MORE_WEIGHTS = "weights_1";

const DECLARED = "attribute vec4 joints_1;\nattribute vec4 weights_1;\n";

// What each of the shader's own two sums is given for the bones it does not read.
const SUMS = [
    ["#include <skinnormal_vertex>", "skinnormal_vertex", "skinMatrix += skinWeight.w * boneMatW;", (axis) =>
        `skinMatrix += weights_1.${axis} * getBoneMatrix( joints_1.${axis} );`],
    ["#include <skinning_vertex>", "skinning_vertex", "skinned += boneMatW * skinVertex * skinWeight.w;", (axis) =>
        `skinned += getBoneMatrix( joints_1.${axis} ) * skinVertex * weights_1.${axis};`],
];

const matrix = new THREE.Matrix4();
const base = new THREE.Vector3();
const spot = new THREE.Vector3();
const bones = new THREE.Vector4();
const shares = new THREE.Vector4();

/**
 * The vertex shader with the second four bones added to the first.
 *
 * @param {string} shader - A material's vertex shader.
 * @returns {string|null} The shader, or null where this build's skinning is not written as expected.
 */
function widened(shader) {
    let made = shader;
    for (const [include, chunk, last, line] of SUMS) {
        if (!made.includes(include)) continue;
        const source = THREE.ShaderChunk[chunk];
        if (!source?.includes(last)) return null;
        // The first four come from the loader summing to 1, and give up what the others hold.
        const scaled = source.replaceAll("skinWeight.", "firstWeight.");
        const lines = ["x", "y", "z", "w"].map(line).join("\n\t");
        const share = chunk === "skinnormal_vertex" ? "firstWeightN" : "firstWeightP";
        made = made.replace(include, "#ifdef USE_SKINNING\n"
            + `vec4 ${share} = skinWeight * ( 1.0 - dot( weights_1, vec4( 1.0 ) ) );\n#endif\n`
            + scaled.replaceAll("firstWeight.", `${share}.`)
                .replace(last.replaceAll("skinWeight.", `${share}.`), (found) => `${found}\n\t${lines}`));
    }
    return DECLARED + made;
}

/**
 * Teach a material to read eight bones, once.
 *
 * @param {THREE.Material} material - The material, changed in place.
 * @returns {void}
 */
function widenMaterial(material) {
    if (material.userData.wasEightBones) return;
    material.userData.wasEightBones = true;
    const compile = material.onBeforeCompile;
    const key = material.customProgramCacheKey;
    material.onBeforeCompile = function (shader, renderer) {
        compile?.call(this, shader, renderer);
        const made = widened(shader.vertexShader);
        if (made) shader.vertexShader = made;
    };
    material.customProgramCacheKey = function () {
        return `${key.call(this)}|eight bones`;
    };
    material.needsUpdate = true;
}

/**
 * Where a corner stands once its eight bones have moved it, for whatever reads the shape outside a shader.
 *
 * @this {THREE.SkinnedMesh}
 * @param {number} index - The corner.
 * @param {THREE.Vector3} vector - Its place at rest, changed in place.
 * @returns {THREE.Vector3} The same vector.
 */
function applyEightBones(index, vector) {
    const { attributes } = this.geometry;
    base.copy(vector).applyMatrix4(this.bindMatrix);
    vector.set(0, 0, 0);
    shares.fromBufferAttribute(attributes[MORE_WEIGHTS], index);
    const rest = 1 - (shares.x + shares.y + shares.z + shares.w);
    for (const [joints, weights, share] of [
        [attributes.skinIndex, attributes.skinWeight, rest],
        [attributes[MORE_JOINTS], attributes[MORE_WEIGHTS], 1],
    ]) {
        bones.fromBufferAttribute(joints, index);
        shares.fromBufferAttribute(weights, index);
        for (let axis = 0; axis < 4; axis += 1) {
            const weight = shares.getComponent(axis) * share;
            if (weight === 0) continue;
            const bone = bones.getComponent(axis);
            matrix.multiplyMatrices(this.skeleton.bones[bone].matrixWorld, this.skeleton.boneInverses[bone]);
            vector.addScaledVector(spot.copy(base).applyMatrix4(matrix), weight);
        }
    }
    return vector.applyMatrix4(this.bindMatrixInverse);
}

/**
 * Draw every skin of a loaded model with all the bones its file holds.
 *
 * @param {THREE.Object3D} root - The loaded model.
 * @returns {void}
 */
export function readEveryBone(root) {
    root.traverse((child) => {
        const attributes = child.isSkinnedMesh ? child.geometry?.attributes : null;
        if (!attributes?.[MORE_JOINTS] || !attributes[MORE_WEIGHTS]) return;
        for (const material of [child.material].flat()) if (material) widenMaterial(material);
        child.applyBoneTransform = applyEightBones;
    });
}
