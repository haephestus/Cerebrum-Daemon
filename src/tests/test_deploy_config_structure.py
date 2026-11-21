"""Canonical user deploy-config checks."""

from features.user.service.deploy_config import deployment_mode, is_cloud, is_local


def test_deploy_config_is_canonical():
    assert deployment_mode.__module__ == "features.user.service.deploy_config"
    assert is_cloud.__module__ == "features.user.service.deploy_config"
    assert is_local.__module__ == "features.user.service.deploy_config"
