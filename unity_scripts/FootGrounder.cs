using UnityEngine;
using System.Collections.Generic;

[DefaultExecutionOrder(10000)]
public class FootGrounder : MonoBehaviour
{
    public bool enableGrounding = true;
    public bool autoGround = true;
    public float groundY = 0f;
    public float extraLift = 0f;
    public bool flattenFeet = true;
    [Range(0f, 1f)] public float flattenAmount = 1f;
    public bool showDebug = false;

    Transform hips;
    Transform[] footBone = new Transform[2], toeBone = new Transform[2];
    Quaternion[] footRestRot = new Quaternion[2];
    Vector3[] footRestFwd = new Vector3[2], lastFwd = new Vector3[2];
    List<Transform> contacts = new List<Transform>();
    List<float> restOffset = new List<float>();

    void Start()
    {
        Animator anim = GetComponentInChildren<Animator>();
        if (anim == null || !anim.isHuman)
        {
            Debug.LogWarning("[FootGrounder] Humanoid Animator가 없습니다.");
            enabled = false;
            return;
        }
        hips = anim.GetBoneTransform(HumanBodyBones.Hips);

        foreach (var id in new[] { HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot,
                                   HumanBodyBones.LeftToes, HumanBodyBones.RightToes })
        {
            Transform t = anim.GetBoneTransform(id);
            if (t == null) continue;
            contacts.Add(t);
            if ((id == HumanBodyBones.LeftToes || id == HumanBodyBones.RightToes) && t.childCount > 0)
                contacts.Add(t.GetChild(0));
        }

        footBone[0] = anim.GetBoneTransform(HumanBodyBones.LeftFoot);
        footBone[1] = anim.GetBoneTransform(HumanBodyBones.RightFoot);
        toeBone[0] = anim.GetBoneTransform(HumanBodyBones.LeftToes);
        toeBone[1] = anim.GetBoneTransform(HumanBodyBones.RightToes);
        for (int s = 0; s < 2; s++)
        {
            if (footBone[s] == null || toeBone[s] == null) continue;
            footRestRot[s] = footBone[s].rotation;
            Vector3 f = toeBone[s].position - footBone[s].position; f.y = 0f;
            footRestFwd[s] = f.sqrMagnitude > 1e-8f ? f.normalized : transform.forward;
            lastFwd[s] = footRestFwd[s];
        }

        if (autoGround) groundY = transform.position.y;
        foreach (var c in contacts)
            restOffset.Add(c.position.y - groundY);
    }

    void LateUpdate()
    {
        if (flattenFeet) FlattenFeet();
        if (!enableGrounding || hips == null || contacts.Count == 0) return;

        float lowest = float.MaxValue;
        for (int i = 0; i < contacts.Count; i++)
            lowest = Mathf.Min(lowest, contacts[i].position.y - restOffset[i]);

        float delta = (groundY + extraLift) - lowest;
        hips.position += Vector3.up * delta;
    }

    void FlattenFeet()
    {
        for (int s = 0; s < 2; s++)
        {
            if (footBone[s] == null || toeBone[s] == null) continue;
            Vector3 cur = toeBone[s].position - footBone[s].position; cur.y = 0f;
            if (cur.sqrMagnitude < 1e-8f) cur = lastFwd[s];
            cur.Normalize(); lastFwd[s] = cur;
            float yaw = Vector3.SignedAngle(footRestFwd[s], cur, Vector3.up);
            Quaternion flat = Quaternion.AngleAxis(yaw, Vector3.up) * footRestRot[s];
            footBone[s].rotation = Quaternion.Slerp(footBone[s].rotation, flat, flattenAmount);
        }
    }

    void OnDrawGizmos()
    {
        if (!showDebug || contacts == null) return;
        Gizmos.color = Color.yellow;
        for (int i = 0; i < contacts.Count && i < restOffset.Count; i++)
        {
            Vector3 p = contacts[i].position; p.y -= restOffset[i];
            Gizmos.DrawSphere(p, 0.03f);
        }
    }
}
