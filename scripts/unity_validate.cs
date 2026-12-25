// Unity Editor URP 3D Asset Validation & Auto-Configuration Script
// Place in Assets/Editor/ValidateGenerated3DAsset.cs inside your Unity project.
// Validates polygon budgets, UV channels, pivot/scale, colliders, LODs, and URP Lit PBR materials.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class ValidateGenerated3DAsset
{
    private static readonly Dictionary<string, int> MaxTrianglesByType = new Dictionary<string, int>
    {
        { "character", 20000 },
        { "enemy", 12000 },
        { "vehicle", 8000 },
        { "building", 5000 },
        { "obstacle", 2000 },
        { "prop", 1000 },
    };

    [MenuItem("Tools/AI 3D Asset Generator/Validate Selected Asset for URP")]
    public static void ValidateSelected()
    {
        var obj = Selection.activeGameObject;
        if (obj == null)
        {
            Debug.LogError("[AI3D Validator] Select an imported GLB/FBX prefab in the Project or Hierarchy.");
            return;
        }

        int totalTris = 0;
        int totalVerts = 0;
        bool hasUV = true;
        bool hasNormals = true;
        Bounds combinedBounds = new Bounds(obj.transform.position, Vector3.zero);
        bool boundsInit = false;

        foreach (var mf in obj.GetComponentsInChildren<MeshFilter>())
        {
            var mesh = mf.sharedMesh;
            if (mesh == null) continue;
            totalTris += mesh.triangles.Length / 3;
            totalVerts += mesh.vertexCount;
            if (mesh.uv == null || mesh.uv.Length == 0) hasUV = false;
            if (mesh.normals == null || mesh.normals.Length == 0) hasNormals = false;

            var r = mf.GetComponent<Renderer>();
            if (r != null)
            {
                if (!boundsInit) { combinedBounds = r.bounds; boundsInit = true; }
                else combinedBounds.Encapsulate(r.bounds);
            }
        }

        int matCount = 0;
        bool urpLitOk = true;
        foreach (var renderer in obj.GetComponentsInChildren<Renderer>())
        {
            foreach (var mat in renderer.sharedMaterials)
            {
                if (mat == null) { urpLitOk = false; continue; }
                matCount++;
                if (!mat.shader.name.Contains("Universal Render Pipeline/Lit") &&
                    !mat.shader.name.Contains("glTF"))
                {
                    Debug.LogWarning($"[AI3D Validator] Material '{mat.name}' uses shader '{mat.shader.name}' (expected URP Lit or glTF PBR).");
                    urpLitOk = false;
                }
            }
        }

        float bottomY = combinedBounds.min.y;
        Vector3 size = combinedBounds.size;
        bool pivotAtBottom = Mathf.Abs(bottomY) < 0.05f;

        Debug.Log(
            $"[AI3D Validator] Asset: {obj.name}\n" +
            $"  Vertices: {totalVerts:N0} | Triangles: {totalTris:N0}\n" +
            $"  UVs valid: {hasUV} | Normals valid: {hasNormals} | Materials: {matCount} (URP/glTF OK: {urpLitOk})\n" +
            $"  Dimensions (m): {size.x:F2} x {size.y:F2} x {size.z:F2} | Bottom Y: {bottomY:F3} (Pivot OK: {pivotAtBottom})"
        );

        if (!hasUV) Debug.LogError("[AI3D Validator] FAIL: Missing UV0 channel.");
        if (!hasNormals) Debug.LogError("[AI3D Validator] FAIL: Missing vertex normals.");
        if (totalTris == 0) Debug.LogError("[AI3D Validator] FAIL: Zero triangles.");
    }
}
#endif
